"""Process ancestry, location, command-line, and workload-relative behavior analysis."""

from __future__ import annotations

import os
import re
from typing import Sequence

from aurora.detect.signals import DetectionSignal
from aurora.telemetry.process_tracker import ProcessLifecycleEvent, ProcessRecord

# Parents that normally should not spawn scripting engines or system shells.
_OFFICE_AND_DOC_PARENTS = frozenset({
    "winword.exe", "excel.exe", "powerpnt.exe", "outlook.exe", "msaccess.exe",
    "acrord32.exe", "acrobat.exe", "foxitreader.exe",
})

_BROWSER_PARENTS = frozenset({
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe",
})

_SHELL_AND_LOLBIN_CHILDREN = frozenset({
    "powershell.exe", "pwsh.exe", "cmd.exe", "wscript.exe", "cscript.exe",
    "mshta.exe", "regsvr32.exe", "rundll32.exe", "certutil.exe", "bitsadmin.exe",
    "wmic.exe", "installutil.exe", "msiexec.exe",
})

_SUSPICIOUS_PATH_FRAGMENTS = (
    "\\appdata\\local\\temp\\",
    "\\windows\\temp\\",
    "\\users\\public\\",
    "\\downloads\\",
    "\\start menu\\programs\\startup\\",
    "\\$recycle.bin\\",
    "/tmp/",  # noqa: S108 - detection rule matching path substrings, not writing temp files
)

_HIGH_RISK_CMDLINE_PATTERNS: tuple[tuple[str, re.Pattern[str], str, float], ...] = (
    (
        "proc_encoded_powershell",
        re.compile(r"(?:^|\s)-(?:e|en|enc|encodedcommand)\s+[A-Za-z0-9+/=]{16,}", re.IGNORECASE),
        "Encoded PowerShell command execution",
        0.78,
    ),
    (
        "proc_download_cradle",
        re.compile(
            r"(?:downloadstring|downloadfile|invoke-webrequest|invoke-restmethod|iwr\s+http|certutil.*-urlcache|bitsadmin.*/transfer)",
            re.IGNORECASE,
        ),
        "Script download-and-execute cradle pattern",
        0.74,
    ),
    (
        "proc_shadow_delete",
        re.compile(r"(?:vssadmin\s+delete\s+shadows|wmic\s+shadowcopy\s+delete|bcdedit.*recoveryenabled\s+no)", re.IGNORECASE),
        "Volume shadow copy or recovery tampering attempt",
        0.92,
    ),
    (
        "proc_defender_tamper",
        re.compile(r"(?:set-mppreference.*disable|add-mppreference\s+-exclusion|sc\s+(?:stop|config)\s+windefend)", re.IGNORECASE),
        "Windows Defender configuration tampering attempt",
        0.90,
    ),
    (
        "proc_hidden_shell",
        re.compile(r"(?:powershell|pwsh).*-(?:w|windowstyle)\s+hidden", re.IGNORECASE),
        "Hidden-window PowerShell invocation",
        0.65,
    ),
)

_BENIGN_COMPILE_PROCESSES = frozenset({
    "cl.exe", "link.exe", "msbuild.exe", "rustc.exe", "cargo.exe", "gcc.exe",
    "clang.exe", "ninja.exe", "cmake.exe", "python.exe", "node.exe", "dotnet.exe",
    "go.exe", "javac.exe",
})

# Known legitimate Windows, browser, IDE, security, and Aurora processes that naturally
# burst CPU during idle/browsing (updates, AV scans, tab rendering, indexing).
_KNOWN_BENIGN_BURST_PROCESSES = frozenset({
    "system", "memory compression", "dwm.exe", "explorer.exe", "svchost.exe",
    "msmpeng.exe", "nissrv.exe", "tiworker.exe", "trustedinstaller.exe",
    "searchindexer.exe", "searchhost.exe", "runtimebroker.exe", "conhost.exe",
    "windowsterminal.exe", "onedrive.exe", "chrome.exe", "msedge.exe",
    "firefox.exe", "brave.exe", "opera.exe", "vivaldi.exe", "code.exe",
    "antigravity.exe", "cursor.exe", "discord.exe", "spotify.exe", "steam.exe",
    "steamwebhelper.exe", "aurora.exe", "auroragui.exe", "llama-server.exe",
})

_AURORA_SELF_BINARIES = frozenset({"aurora.exe", "auroragui.exe", "llama-server.exe"})


def is_unusual_exe_location(exe_path: str) -> bool:
    if not exe_path:
        return False
    norm = os.path.normcase(exe_path).lower().replace("/", "\\")
    if any(frag.replace("/", "\\") in norm for frag in _SUSPICIOUS_PATH_FRAGMENTS):
        return True
    return False


class ProcessBehaviorAnalyzer:
    """Analyzes process ancestry, execution paths, command lines, and resource anomalies."""

    def analyze(
        self,
        *,
        active_processes: Sequence[ProcessRecord],
        lifecycle_events: Sequence[ProcessLifecycleEvent],
        workload: str,
        unfamiliar_process_names: Sequence[str] = (),
    ) -> list[DetectionSignal]:
        signals: list[DetectionSignal] = []
        unfamiliar_set = {name.casefold() for name in unfamiliar_process_names}

        # 1. Inspect newly started processes for ancestry, unusual path, and risky command lines.
        for event in lifecycle_events:
            if event.kind != "started":
                continue
            proc = event.record
            signals.extend(self._inspect_started_process(proc, workload))

        # 2. Inspect active processes for workload-inappropriate resource abuse.
        for proc in active_processes:
            signals.extend(self._inspect_active_process(proc, workload, unfamiliar_set))

        return signals

    def _inspect_started_process(self, proc: ProcessRecord, workload: str) -> list[DetectionSignal]:
        found: list[DetectionSignal] = []
        name_l = proc.name.casefold()
        parent_l = proc.parent_name.casefold()

        # A. Unexpected process ancestry (Office/Browser -> Shell/LOLBin)
        if name_l in _SHELL_AND_LOLBIN_CHILDREN:
            if parent_l in _OFFICE_AND_DOC_PARENTS:
                found.append(
                    DetectionSignal(
                        source="process_behavior",
                        rule_id="proc_office_spawn_shell",
                        title=f"Document app {proc.parent_name} spawned {proc.name}",
                        description=(
                            f"Unexpected process ancestry: {proc.parent_name} (PPID {proc.ppid}) "
                            f"launched {proc.name} (PID {proc.pid}) during {workload} workload."
                        ),
                        severity="critical",
                        confidence=0.84,
                        workload=workload,
                        pid=proc.pid,
                        process_name=proc.name,
                        exe_path=proc.exe_path or None,
                        evidence={
                            "parent_name": proc.parent_name,
                            "ppid": proc.ppid,
                            "create_time": proc.create_time,
                            "ancestry": list(proc.ancestry),
                            "exe_sha256": proc.exe_sha256,
                            "cmdline_summary": proc.cmdline_summary,
                        },
                    )
                )
            elif parent_l in _BROWSER_PARENTS:
                found.append(
                    DetectionSignal(
                        source="process_behavior",
                        rule_id="proc_browser_spawn_shell",
                        title=f"Browser {proc.parent_name} spawned {proc.name}",
                        description=(
                            f"Browser process {proc.parent_name} launched scripting/system binary "
                            f"{proc.name} (PID {proc.pid})."
                        ),
                        severity="warning",
                        confidence=0.72,
                        workload=workload,
                        pid=proc.pid,
                        process_name=proc.name,
                        exe_path=proc.exe_path or None,
                        evidence={
                            "parent_name": proc.parent_name,
                            "ppid": proc.ppid,
                            "create_time": proc.create_time,
                            "ancestry": list(proc.ancestry),
                            "exe_sha256": proc.exe_sha256,
                        },
                    )
                )

        # B. Execution from unusual/temporary/user-writable drop location
        if is_unusual_exe_location(proc.exe_path) and name_l not in _AURORA_SELF_BINARIES:
            # During compilation, temporary build binaries can legitimately run in temp dirs;
            # downgrade confidence in compile workload unless it's a startup path.
            in_startup = "\\startup\\" in os.path.normcase(proc.exe_path).lower()
            if in_startup:
                conf = 0.78
                sev = "warning"
            elif workload == "compile":
                conf = 0.35
                sev = "info"
            else:
                conf = 0.62
                sev = "warning"
            found.append(
                DetectionSignal(
                    source="process_behavior",
                    rule_id="proc_unusual_location",
                    title=f"Executable launched from unusual path: {proc.name}",
                    description=(
                        f"{proc.name} (PID {proc.pid}) started from {proc.exe_path} "
                        f"while workload was {workload}."
                    ),
                    severity=sev,  # type: ignore[arg-type]
                    confidence=conf,
                    workload=workload,
                    pid=proc.pid,
                    process_name=proc.name,
                    exe_path=proc.exe_path,
                    file_path=proc.exe_path,
                    evidence={
                        "parent_name": proc.parent_name,
                        "create_time": proc.create_time,
                        "ancestry": list(proc.ancestry),
                        "exe_sha256": proc.exe_sha256,
                        "in_startup": in_startup,
                    },
                )
            )

        # C. High-risk command-line patterns
        if proc.cmdline_summary:
            for rule_id, pattern, label, conf in _HIGH_RISK_CMDLINE_PATTERNS:
                if pattern.search(proc.cmdline_summary):
                    found.append(
                        DetectionSignal(
                            source="process_behavior",
                            rule_id=rule_id,
                            title=f"{label}: {proc.name}",
                            description=(
                                f"Suspicious execution pattern detected for {proc.name} "
                                f"(PID {proc.pid}, parent {proc.parent_name or 'unknown'})."
                            ),
                            severity="critical" if conf >= 0.85 else "warning",
                            confidence=conf,
                            workload=workload,
                            pid=proc.pid,
                            process_name=proc.name,
                            exe_path=proc.exe_path or None,
                            evidence={
                                "parent_name": proc.parent_name,
                                "create_time": proc.create_time,
                                "cmdline_summary": proc.cmdline_summary,
                                "exe_sha256": proc.exe_sha256,
                            },
                        )
                    )

        return found

    def _inspect_active_process(
        self, proc: ProcessRecord, workload: str, unfamiliar_set: set[str]
    ) -> list[DetectionSignal]:
        found: list[DetectionSignal] = []
        name_l = proc.name.casefold()

        # High CPU consumption by a process from an unusual path during quiet/browsing workloads.
        if workload in {"idle", "browsing"} and proc.cpu_percent >= 35.0:
            if is_unusual_exe_location(proc.exe_path) and name_l not in _AURORA_SELF_BINARIES:
                found.append(
                    DetectionSignal(
                        source="process_behavior",
                        rule_id="proc_unusual_high_cpu",
                        title=f"High CPU ({proc.cpu_percent:.1f}%) by temp/user-path process {proc.name}",
                        description=(
                            f"{proc.name} (PID {proc.pid}, {proc.exe_path}) is consuming "
                            f"{proc.cpu_percent:.1f}% CPU during {workload} workload."
                        ),
                        severity="warning",
                        confidence=0.68,
                        workload=workload,
                        pid=proc.pid,
                        process_name=proc.name,
                        exe_path=proc.exe_path,
                        file_path=proc.exe_path,
                        evidence={
                            "create_time": proc.create_time,
                            "cpu_percent": proc.cpu_percent,
                            "memory_rss_mb": proc.memory_rss_mb,
                            "num_threads": proc.num_threads,
                            "exe_sha256": proc.exe_sha256,
                        },
                    )
                )
            elif (
                proc.cpu_percent >= 50.0
                and name_l in unfamiliar_set
                and name_l not in _BENIGN_COMPILE_PROCESSES
                and name_l not in _KNOWN_BENIGN_BURST_PROCESSES
            ):
                found.append(
                    DetectionSignal(
                        source="process_behavior",
                        rule_id="proc_unfamiliar_resource_hog",
                        title=f"Unfamiliar process {proc.name} high CPU ({proc.cpu_percent:.1f}%) during {workload}",
                        description=(
                            f"Process {proc.name} (PID {proc.pid}) is not part of the learned "
                            f"{workload} baseline and is consuming {proc.cpu_percent:.1f}% CPU."
                        ),
                        severity="warning",
                        confidence=0.52,
                        workload=workload,
                        pid=proc.pid,
                        process_name=proc.name,
                        exe_path=proc.exe_path or None,
                        evidence={
                            "cpu_percent": proc.cpu_percent,
                            "memory_rss_mb": proc.memory_rss_mb,
                        },
                    )
                )
        return found
