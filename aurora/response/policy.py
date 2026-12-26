"""Strict safety policies, immutable OS allowlists, and abstention gates."""

from __future__ import annotations

import ipaddress
import ntpath
import os
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Literal, Mapping, Optional

from aurora.incidents import Incident
from aurora.response.authenticode import SignatureInfo, verify_authenticode
from config import DATA_DIR, ROOT_DIR

_FILE_ATTRIBUTE_REPARSE_POINT = 0x0400

OperatingMode = Literal["OBSERVE", "ASSIST", "AUTO"]
VALID_MODES: frozenset[str] = frozenset({"OBSERVE", "ASSIST", "AUTO"})

# Kernel pseudo-processes and Aurora's own binaries — always protected by name.
_ALWAYS_PROTECTED_NAMES: frozenset[str] = frozenset({
    "system",
    "system idle process",
    "registry",
    "memory compression",
    "ntoskrnl.exe",
    "windefend",
    "aurora.exe",
    "aurora-cli.exe",
    "llama-server.exe",
})

# Windows system/security executables protected when running from a verified OS path
# (or fail-closed when exe_path is unavailable). User-path masquerades such as
# `C:\Temp\svchost.exe` are intentionally NOT shielded by bare filename alone.
_PATH_VERIFIED_SYSTEM_NAMES: frozenset[str] = frozenset({
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "services.exe",
    "lsass.exe",
    "lsaiso.exe",
    "winlogon.exe",
    "svchost.exe",
    "dwm.exe",
    "explorer.exe",
    "fontdrvhost.exe",
    "spoolsv.exe",
    "msmpeng.exe",
    "nissrv.exe",
    "securityhealthservice.exe",
    "securityhealthsystray.exe",
    "smartscreen.exe",
    "audiodg.exe",
    "sihost.exe",
    "taskhostw.exe",
    "ctfmon.exe",
    "conhost.exe",
    "runtimebroker.exe",
    "searchindexer.exe",
})

# Backwards-compatible union of all protected Windows / Aurora process names.
PROTECTED_PROCESS_NAMES: frozenset[str] = _ALWAYS_PROTECTED_NAMES | _PATH_VERIFIED_SYSTEM_NAMES

# Path prefixes that must NEVER be quarantined or modified automatically.
PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "c:\\windows\\",
    "c:\\program files\\",
    "c:\\program files (x86)\\",
    "c:\\programdata\\microsoft\\windows defender\\",
    "c:\\programdata\\microsoft\\windows\\",
    "c:\\boot\\",
    "c:\\efi\\",
    "/bin/",
    "/sbin/",
    "/usr/",
    "/etc/",
    "/lib/",
    "/System/",
)

ALLOWED_REVERSIBLE_ACTIONS: frozenset[str] = frozenset({
    "suspend_process",
    "quarantine_file",
    "block_endpoint",
})


@dataclass(frozen=True, slots=True)
class PolicyDecision:
    """Result of evaluating a proposed response against Aurora's safety policy."""

    outcome: Literal["execute", "require_approval", "abstain", "deny"]
    action_type: str
    reason: str
    reversible: bool = True
    checks_passed: list[str] = field(default_factory=list)
    checks_failed: list[str] = field(default_factory=list)


def _dynamic_protected_prefixes() -> tuple[str, ...]:
    """Derive active Windows OS protected directories from host environment variables."""
    prefixes: list[str] = list(PROTECTED_PATH_PREFIXES)
    for var in ("SystemRoot", "WINDIR", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"):
        val = os.environ.get(var, "").strip()
        if val:
            norm = ntpath.normpath(val.replace("/", "\\")).lower().rstrip("\\") + "\\"
            if norm not in prefixes:
                prefixes.append(norm)
    progdata = os.environ.get("ProgramData", "").strip()
    if progdata:
        base = ntpath.normpath(progdata.replace("/", "\\")).lower().rstrip("\\")
        for sub in ("\\microsoft\\windows defender\\", "\\microsoft\\windows\\"):
            p = base + sub
            if p not in prefixes:
                prefixes.append(p)
    sysdrive = os.environ.get("SystemDrive", "").strip()
    if sysdrive:
        drv = sysdrive.rstrip("\\/").lower()
        for sub in ("\\boot\\", "\\efi\\"):
            p = drv + sub
            if p not in prefixes:
                prefixes.append(p)
    return tuple(prefixes)


def is_reparse_or_symlink(path: str | Path) -> tuple[bool, str]:
    """Return (True, reason) if ``path`` or any existing ancestor is a symlink/junction/reparse point."""
    raw = Path(path)
    candidates = [raw, *raw.parents]
    for candidate in candidates:
        try:
            st = os.lstat(candidate)
        except OSError:
            continue
        if stat.S_ISLNK(st.st_mode):
            return True, f"path component is a symlink: {candidate}"
        attrs = getattr(st, "st_file_attributes", 0)
        if attrs & _FILE_ATTRIBUTE_REPARSE_POINT:
            return True, f"path component is a Windows reparse point/junction: {candidate}"
    return False, ""


class SafetyPolicy:
    """Enforces mode rules, allowlists, confidence/corroboration gates, and abstention."""

    def __init__(
        self,
        *,
        auto_confidence_threshold: float = 0.85,
        assist_confidence_threshold: float = 0.65,
        min_sources_for_auto: int = 2,
        allowlisted_processes: Optional[set[str]] = None,
        allowlisted_paths: Optional[set[str]] = None,
        allowlisted_ips: Optional[set[str]] = None,
        own_pid: Optional[int] = None,
        signature_checker: Callable[[str], SignatureInfo] = verify_authenticode,
    ) -> None:
        self.auto_confidence_threshold = auto_confidence_threshold
        self.assist_confidence_threshold = assist_confidence_threshold
        self.min_sources_for_auto = max(2, min_sources_for_auto)
        self.allowlisted_processes = {p.casefold() for p in (allowlisted_processes or set())}
        self.allowlisted_paths = {self._norm(p) for p in (allowlisted_paths or set())}
        self.allowlisted_ips = set(allowlisted_ips or set())
        self.own_pid = os.getpid() if own_pid is None else own_pid
        self._signature_checker = signature_checker
        self._protected_prefixes = _dynamic_protected_prefixes()
        self._protected_roots = (
            self._norm(ROOT_DIR),
            self._norm(DATA_DIR),
        )

    @staticmethod
    def _norm(path: str) -> str:
        raw = path.strip()
        if len(raw) >= 2 and raw[1] == ":" and raw[0].isalpha():
            return ntpath.normpath(raw.replace("/", "\\")).lower()
        return os.path.normcase(os.path.abspath(raw)).lower().replace("/", "\\")

    def _matches_protected_norm(self, norm: str) -> tuple[bool, str]:
        for prefix in self._protected_prefixes:
            p_norm = prefix.replace("/", "\\").lower()
            if norm.startswith(p_norm):
                return True, f"matches protected OS prefix {prefix}"
        for root in self._protected_roots:
            if norm == root or norm.startswith(root.rstrip("\\") + "\\"):
                return True, "inside Aurora installation or data directory"
        for allowed in self.allowlisted_paths:
            if norm == allowed or norm.startswith(allowed.rstrip("\\") + "\\"):
                return True, "matches user allowlisted path"
        return False, ""

    def is_protected_process(self, *, pid: Optional[int] = None, name: str = "", exe_path: str = "") -> tuple[bool, str]:
        if pid is not None and (pid <= 4 or pid == self.own_pid):
            return True, f"PID {pid} is a protected system or Aurora self PID"
        name_l = name.strip().casefold()
        if name_l in _ALWAYS_PROTECTED_NAMES:
            return True, f"Process {name!r} is in the immutable protected system/Aurora process list"
        if name_l in self.allowlisted_processes:
            return True, f"Process {name!r} is explicitly allowlisted"
        if exe_path:
            protected_path, reason = self.is_protected_path(exe_path)
            if protected_path:
                return True, f"Process executable resides in protected path ({reason})"
            # Path was provided and verified OUTSIDE protected OS/Aurora roots:
            # do NOT shield a potential masquerade (e.g. C:\Temp\svchost.exe).
            return False, ""
        if name_l in _PATH_VERIFIED_SYSTEM_NAMES:
            return True, f"Process {name!r} is a protected Windows system process (path unavailable; fail-closed)"
        return False, ""

    def is_protected_path(self, path: str) -> tuple[bool, str]:
        if not path or not path.strip():
            return True, "empty path"
        # Reject symlinks, junctions, and reparse points to prevent protected-path escape.
        is_link, link_reason = is_reparse_or_symlink(path)
        if is_link:
            return True, f"refusing symlink/junction/reparse target ({link_reason})"

        # Check both lexical path AND resolved canonical path when the file exists.
        lexical = self._norm(path)
        prot, reason = self._matches_protected_norm(lexical)
        if prot:
            return True, reason

        try:
            if os.path.lexists(path):
                resolved = self._norm(os.path.realpath(path))
                if resolved != lexical:
                    prot_r, reason_r = self._matches_protected_norm(resolved)
                    if prot_r:
                        return True, f"canonical target {reason_r}"
        except OSError:
            return True, "could not safely resolve filesystem path"

        if Path(path).is_dir():
            return True, "directories are never quarantined"
        return False, ""

    def is_protected_ip(self, ip: str) -> tuple[bool, str]:
        if not ip:
            return True, "empty IP"
        if ip in self.allowlisted_ips:
            return True, f"IP {ip} is allowlisted"
        try:
            addr = ipaddress.ip_address(ip)
        except ValueError:
            return True, f"invalid IP address {ip!r}"
        if addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
            return True, f"non-routable/local IP {ip} cannot be blocked"
        return False, ""

    def evaluate(
        self,
        incident: Incident,
        *,
        mode: OperatingMode,
        emergency_disabled: bool = False,
        explicit_approval: bool = False,
        manual_proposal: bool = False,
    ) -> PolicyDecision:
        """Evaluate whether an incident's recommended action is safe and permitted."""
        rec: Mapping[str, Any] = incident.recommended_response or {}
        action_type = str(rec.get("action_type", "none"))
        target: Mapping[str, Any] = rec.get("target") or {}
        passed: list[str] = []
        failed: list[str] = []

        if action_type == "none":
            return PolicyDecision("abstain", "none", "No remediation action recommended.", checks_passed=passed)

        if action_type not in ALLOWED_REVERSIBLE_ACTIONS:
            return PolicyDecision(
                "deny",
                action_type,
                f"Action {action_type!r} is not in the reversible allowlist.",
                reversible=False,
                checks_failed=[f"unsupported_action:{action_type}"],
            )
        passed.append("reversible_action_type")

        # Hard safety checks (apply even with explicit approval so Aurora NEVER harms OS!)
        if action_type == "suspend_process":
            prot, why = self.is_protected_process(
                pid=target.get("pid"),
                name=str(target.get("name", "")),
                exe_path=str(target.get("exe_path", "")),
            )
            if prot:
                failed.append(f"protected_process:{why}")
                return PolicyDecision("deny", action_type, f"Refused: {why}", checks_passed=passed, checks_failed=failed)
            passed.append("target_process_not_protected")

        elif action_type == "quarantine_file":
            prot, why = self.is_protected_path(str(target.get("path", "")))
            if prot:
                failed.append(f"protected_path:{why}")
                return PolicyDecision("deny", action_type, f"Refused: {why}", checks_passed=passed, checks_failed=failed)
            passed.append("target_path_not_protected")

        elif action_type == "block_endpoint":
            prot, why = self.is_protected_ip(str(target.get("remote_ip", "")))
            if prot:
                failed.append(f"protected_ip:{why}")
                return PolicyDecision("deny", action_type, f"Refused: {why}", checks_passed=passed, checks_failed=failed)
            passed.append("target_ip_not_protected")

        # ML score alone can NEVER justify host modification.
        # Non-telemetry proposals (assistant_proposal / operator_manual) never count as
        # independent telemetry corroboration and are ONLY permitted in ASSIST mode where
        # explicit human operator approval is mandatory (never AUTO).
        if not incident.has_non_ml_corroboration():
            if manual_proposal and mode == "ASSIST":
                passed.append("manual_proposal_requires_human_approval")
            else:
                failed.append("ml_only_no_host_corroboration")
                return PolicyDecision(
                    "abstain",
                    action_type,
                    "Abstained: ML/statistical score or uncorroborated proposal never justifies autonomous remediation.",
                    checks_passed=passed,
                    checks_failed=failed,
                )
        else:
            passed.append("non_ml_corroboration_present")

        # Mode and emergency-disable gates
        if emergency_disabled:
            failed.append("emergency_disable_active")
            return PolicyDecision(
                "abstain",
                action_type,
                "Abstained: emergency autonomous disable switch is active.",
                checks_passed=passed,
                checks_failed=failed,
            )

        if mode == "OBSERVE":
            return PolicyDecision(
                "abstain",
                action_type,
                "OBSERVE mode: recorded recommendation only; system never modified.",
                checks_passed=passed,
            )

        if mode == "ASSIST":
            if explicit_approval:
                passed.append("explicit_user_approval")
                return PolicyDecision(
                    "execute",
                    action_type,
                    "ASSIST mode: explicitly approved by operator.",
                    checks_passed=passed,
                )
            if incident.confidence < self.assist_confidence_threshold:
                failed.append("below_assist_confidence")
                return PolicyDecision(
                    "abstain",
                    action_type,
                    f"Abstained: confidence {incident.confidence:.2f} < {self.assist_confidence_threshold:.2f}.",
                    checks_passed=passed,
                    checks_failed=failed,
                )
            return PolicyDecision(
                "require_approval",
                action_type,
                "ASSIST mode: queued for explicit operator approval before execution.",
                checks_passed=passed,
            )

        # AUTO mode: strict multi-source corroboration + high confidence required
        if explicit_approval:
            passed.append("explicit_user_approval")
            return PolicyDecision("execute", action_type, "Explicitly approved by operator.", checks_passed=passed)

        # Count ONLY independent concrete telemetry sources (exclude ML/baseline/temporal/proposals).
        # This prevents a single sensor warning + its own temporal echo from crossing the AUTO gate.
        concrete_sources = incident.non_statistical_sources()
        if len(concrete_sources) < self.min_sources_for_auto:
            failed.append(f"insufficient_sources:{len(concrete_sources)}<{self.min_sources_for_auto}")
            return PolicyDecision(
                "require_approval",
                action_type,
                (
                    f"AUTO abstained (needs >= {self.min_sources_for_auto} independent non-statistical "
                    f"sources, got {len(concrete_sources)}: {concrete_sources}); downgraded to operator approval."
                ),
                checks_passed=passed,
                checks_failed=failed,
            )
        passed.append("multi_source_corroboration")

        # Require verified process-instance create_time before autonomous suspension (prevents PID reuse).
        if action_type == "suspend_process":
            ct_val = target.get("create_time")
            try:
                has_ct = ct_val is not None and float(ct_val) > 0.0
            except (TypeError, ValueError):
                has_ct = False
            if not has_ct:
                failed.append("missing_process_create_time")
                return PolicyDecision(
                    "require_approval",
                    action_type,
                    "AUTO abstained (missing process create_time for PID-reuse verification); downgraded to operator approval.",
                    checks_passed=passed,
                    checks_failed=failed,
                )
            passed.append("process_create_time_present")

        # Never auto-suspend or auto-quarantine a validly Authenticode-signed binary
        # without explicit human review (prevents false positives on legitimate Windows/vendor apps).
        if action_type in {"suspend_process", "quarantine_file"}:
            sig_path = str(target.get("exe_path") if action_type == "suspend_process" else target.get("path", "")).strip()
            if sig_path:
                sig_info = self._signature_checker(sig_path)
                if sig_info.signed_valid:
                    failed.append("signed_binary_requires_approval")
                    return PolicyDecision(
                        "require_approval",
                        action_type,
                        f"AUTO abstained (target {sig_path!r} has a valid Authenticode signature); downgraded to operator approval.",
                        checks_passed=passed,
                        checks_failed=failed,
                    )
                passed.append(f"signature_checked:{sig_info.status}")

        if incident.confidence < self.auto_confidence_threshold:
            failed.append(f"below_auto_confidence:{incident.confidence:.2f}<{self.auto_confidence_threshold:.2f}")
            return PolicyDecision(
                "require_approval",
                action_type,
                (
                    f"AUTO abstained (confidence {incident.confidence:.2f} < "
                    f"{self.auto_confidence_threshold:.2f}); downgraded to operator approval."
                ),
                checks_passed=passed,
                checks_failed=failed,
            )
        passed.append("auto_confidence_met")

        return PolicyDecision(
            "execute",
            action_type,
            f"AUTO policy satisfied ({len(concrete_sources)} independent sources, confidence {incident.confidence:.2f}).",
            checks_passed=passed,
        )
