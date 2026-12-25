"""Network behavior analysis: suspicious process egress, rare ports, fan-out, and beaconing."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Mapping, Sequence

from aurora.detect.process_analyzer import is_unusual_exe_location
from aurora.detect.signals import DetectionSignal
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkEvent
from aurora.telemetry.process_tracker import ProcessRecord

_BROWSER_NAMES = frozenset({
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe",
    "vivaldi.exe", "arc.exe", "safari", "chromium",
})

# Legitimate Windows cloud-sync, chat, IDE, and game launcher apps that maintain
# regular HTTPS (443/80) heartbeats and multi-CDN fan-out. Still monitored if they
# ever contact high-risk C2 ports or run from unusual paths.
_KNOWN_HEARTBEAT_AND_CDN_APPS = frozenset({
    "onedrive.exe", "discord.exe", "slack.exe", "teams.exe", "ms-teams.exe",
    "spotify.exe", "steam.exe", "steamwebhelper.exe", "epicgameslauncher.exe",
    "svchost.exe", "searchhost.exe", "widgets.exe", "code.exe", "antigravity.exe",
    "cursor.exe", "githubdesktop.exe", "dropbox.exe", "googledrivefs.exe",
    "aurora.exe", "auroragui.exe",
})

_STANDARD_WEB_PORTS = frozenset({80, 443})

_SUSPICIOUS_EGRESS_PROCS = frozenset({
    "powershell.exe", "pwsh.exe", "cmd.exe", "wscript.exe", "cscript.exe",
    "mshta.exe", "regsvr32.exe", "rundll32.exe", "certutil.exe", "bitsadmin.exe",
})

_SUSPICIOUS_REMOTE_PORTS = frozenset({
    4444, 4445, 1337, 31337, 5555, 6667, 6697, 8444, 9001, 9050, 9150,
})


class NetworkBehaviorAnalyzer:
    """Detects unexpected outbound endpoints, fan-out bursts, and periodic beaconing."""

    def __init__(
        self,
        *,
        fanout_window_seconds: float = 60.0,
        fanout_threshold: int = 15,
        beacon_min_samples: int = 5,
    ) -> None:
        self._fanout_window = fanout_window_seconds
        self._fanout_threshold = fanout_threshold
        self._beacon_min_samples = beacon_min_samples
        # pid -> deque of (monotonic_ts, remote_ip)
        self._recent_endpoints: dict[int, deque[tuple[float, str]]] = defaultdict(lambda: deque(maxlen=128))
        # (pid, remote_ip, remote_port) -> deque of monotonic connection open times
        self._beacon_history: dict[tuple[int, str, int], deque[float]] = defaultdict(lambda: deque(maxlen=24))

    def analyze(
        self,
        *,
        active_connections: Sequence[ConnectionRecord],
        network_events: Sequence[NetworkEvent],
        processes_by_pid: Mapping[int, ProcessRecord],
        workload: str,
        now_monotonic: float | None = None,
    ) -> list[DetectionSignal]:
        now = time.monotonic() if now_monotonic is None else now_monotonic
        signals: list[DetectionSignal] = []

        for event in network_events:
            if event.kind != "opened":
                continue
            conn = event.connection
            if not conn.is_outbound_external:
                continue

            proc = processes_by_pid.get(conn.pid)
            proc_name = (proc.name if proc else conn.process_name) or "unknown"
            proc_name_l = proc_name.casefold()
            exe_path = proc.exe_path if proc else ""
            endpoint = f"{conn.remote_addr}:{conn.remote_port}"
            proc_identity = {
                "create_time": proc.create_time if proc else None,
                "exe_sha256": proc.exe_sha256 if proc else None,
                "parent_name": proc.parent_name if proc else "",
                "ancestry": list(proc.ancestry) if proc else [],
            }

            # 1. Scripting / LOLBin or unusual-path executable opening external connection
            if proc_name_l in _SUSPICIOUS_EGRESS_PROCS or is_unusual_exe_location(exe_path):
                is_lolbin = proc_name_l in _SUSPICIOUS_EGRESS_PROCS
                # During compile workload, standard HTTPS from PowerShell/cmd (pip, git, winget) is low-risk info.
                compile_https = (
                    workload == "compile"
                    and proc_name_l in {"powershell.exe", "pwsh.exe", "cmd.exe"}
                    and conn.remote_port in _STANDARD_WEB_PORTS
                    and not is_unusual_exe_location(exe_path)
                )
                signals.append(
                    DetectionSignal(
                        source="network_behavior",
                        rule_id="net_suspicious_process_egress",
                        title=f"Unexpected outbound connection from {proc_name} to {endpoint}",
                        description=(
                            f"{proc_name} (PID {conn.pid}"
                            f"{', ' + exe_path if exe_path else ''}) established an external "
                            f"{conn.protocol.upper()} connection to {endpoint} during {workload}."
                        ),
                        severity="info" if compile_https else "warning",
                        confidence=0.35 if compile_https else (0.72 if is_lolbin else 0.65),
                        workload=workload,
                        pid=conn.pid,
                        process_name=proc_name,
                        exe_path=exe_path or None,
                        remote_endpoint=endpoint,
                        evidence={**conn.to_dict(), **proc_identity},
                    )
                )

            # 2. High-risk C2/reverse-shell port from non-browser process
            if conn.remote_port in _SUSPICIOUS_REMOTE_PORTS and proc_name_l not in _BROWSER_NAMES:
                signals.append(
                    DetectionSignal(
                        source="network_behavior",
                        rule_id="net_suspicious_remote_port",
                        title=f"Connection to high-risk port {conn.remote_port} by {proc_name}",
                        description=(
                            f"{proc_name} (PID {conn.pid}) connected to {endpoint} "
                            f"(commonly associated with reverse shells/C2/Tor)."
                        ),
                        severity="warning",
                        confidence=0.70,
                        workload=workload,
                        pid=conn.pid,
                        process_name=proc_name,
                        exe_path=exe_path or None,
                        remote_endpoint=endpoint,
                        evidence={**conn.to_dict(), **proc_identity},
                    )
                )

            # 3. Track per-PID fan-out & beaconing (excluding browsers, unattributed PID<=4/unknown sockets,
            #    and known HTTPS heartbeat/CDN apps)
            is_unattributed = conn.pid <= 4 or proc_name_l in {"unknown", "system", "system idle process"}
            is_known_web_app = (
                proc_name_l in _KNOWN_HEARTBEAT_AND_CDN_APPS
                and conn.remote_port in _STANDARD_WEB_PORTS
                and not is_unusual_exe_location(exe_path)
            )
            if not is_unattributed and proc_name_l not in _BROWSER_NAMES and not is_known_web_app:
                bucket = self._recent_endpoints[conn.pid]
                bucket.append((now, conn.remote_addr))
                while bucket and (now - bucket[0][0]) > self._fanout_window:
                    bucket.popleft()
                unique_ips = {ip for _, ip in bucket}
                if len(unique_ips) >= self._fanout_threshold:
                    signals.append(
                        DetectionSignal(
                            source="network_behavior",
                            rule_id="net_outbound_fanout",
                            title=f"High external endpoint fan-out by {proc_name} ({len(unique_ips)} IPs)",
                            description=(
                                f"Non-browser process {proc_name} (PID {conn.pid}) contacted "
                                f"{len(unique_ips)} unique external IPs within {self._fanout_window:.0f}s."
                            ),
                            severity="warning",
                            confidence=0.66,
                            workload=workload,
                            pid=conn.pid,
                            process_name=proc_name,
                            exe_path=exe_path or None,
                            remote_endpoint=endpoint,
                            evidence={
                                "unique_external_ips": len(unique_ips),
                                "sample_ips": sorted(unique_ips)[:10],
                                "window_seconds": self._fanout_window,
                                **proc_identity,
                            },
                        )
                    )

                # 4. Periodic beaconing detection (low coefficient of variation across intervals)
                bkey = (conn.pid, conn.remote_addr, conn.remote_port)
                times = self._beacon_history[bkey]
                times.append(now)
                if len(times) >= self._beacon_min_samples + 1:
                    intervals = [times[i] - times[i - 1] for i in range(1, len(times))]
                    intervals = [dt for dt in intervals if dt >= 1.0]
                    if len(intervals) >= self._beacon_min_samples:
                        mean_dt = sum(intervals) / len(intervals)
                        var = sum((dt - mean_dt) ** 2 for dt in intervals) / len(intervals)
                        cv = math.sqrt(var) / mean_dt if mean_dt > 0 else 1.0
                        if 2.0 <= mean_dt <= 300.0 and cv <= 0.15:
                            signals.append(
                                DetectionSignal(
                                    source="network_behavior",
                                    rule_id="net_periodic_beaconing",
                                    title=f"Periodic beaconing by {proc_name} to {endpoint}",
                                    description=(
                                        f"{proc_name} (PID {conn.pid}) reconnected to {endpoint} "
                                        f"{len(intervals)} times at regular ~{mean_dt:.1f}s intervals (CV={cv:.2f})."
                                    ),
                                    severity="warning",
                                    confidence=0.68,
                                    workload=workload,
                                    pid=conn.pid,
                                    process_name=proc_name,
                                    exe_path=exe_path or None,
                                    remote_endpoint=endpoint,
                                    duration_seconds=times[-1] - times[0],
                                    evidence={
                                        "mean_interval_s": round(mean_dt, 2),
                                        "cv": round(cv, 3),
                                        "samples": len(intervals),
                                        **proc_identity,
                                    },
                                )
                            )

        # Bound memory for terminated PIDs.
        if len(self._recent_endpoints) > 512:
            active_pids = {c.pid for c in active_connections}
            for pid in list(self._recent_endpoints):
                if pid not in active_pids:
                    del self._recent_endpoints[pid]
        if len(self._beacon_history) > 1024:
            for key in list(self._beacon_history)[:256]:
                del self._beacon_history[key]

        return signals
