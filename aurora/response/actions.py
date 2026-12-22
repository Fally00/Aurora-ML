"""Reversible host containment actions: process suspend, file quarantine vault, temp IP block."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from uuid import uuid4

import psutil

from aurora.response.policy import SafetyPolicy, is_reparse_or_symlink

LOGGER = logging.getLogger(__name__)
_RULE_SAFE_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class ActionRecord:
    """Persistent record of a proposed, executed, or reverted response action."""

    incident_id: str
    action_type: str  # suspend_process | quarantine_file | block_endpoint
    target: dict[str, Any]
    justification: str
    mode: str
    status: str = "pending"  # pending | executed | reverted | failed | cancelled | denied
    action_id: str = field(default_factory=lambda: uuid4().hex[:12])
    created_at: str = field(default_factory=_utc_now)
    executed_at: Optional[str] = None
    reverted_at: Optional[str] = None
    expires_at_epoch: Optional[float] = None
    undo_metadata: dict[str, Any] = field(default_factory=dict)
    evidence_snapshot: dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "incident_id": self.incident_id,
            "action_type": self.action_type,
            "target": dict(self.target),
            "justification": self.justification,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "executed_at": self.executed_at,
            "reverted_at": self.reverted_at,
            "expires_at_epoch": self.expires_at_epoch,
            "undo_metadata": dict(self.undo_metadata),
            "evidence_snapshot": dict(self.evidence_snapshot),
            "error": self.error,
        }


class QuarantineVault:
    """Controlled, hash-verified, symlink-safe, reversible file quarantine vault."""

    def __init__(self, vault_dir: str | Path, *, policy: Optional[SafetyPolicy] = None) -> None:
        self.vault_dir = Path(vault_dir)
        self._policy = policy or SafetyPolicy()

    def quarantine(
        self,
        file_path: str | Path,
        *,
        action_id: str,
        evidence: dict[str, Any],
        policy: Optional[SafetyPolicy] = None,
    ) -> dict[str, Any]:
        pol = policy or self._policy
        raw = Path(file_path)

        # 1. Independently reject symlinks, junctions, and reparse points BEFORE resolving!
        is_link, link_reason = is_reparse_or_symlink(raw)
        if is_link:
            raise PermissionError(f"Refusing to quarantine symlink/junction/reparse target: {link_reason}")

        prot, prot_reason = pol.is_protected_path(str(raw))
        if prot:
            raise PermissionError(f"Refusing to quarantine protected path {raw}: {prot_reason}")

        if not os.path.lexists(raw):
            raise FileNotFoundError(f"Cannot quarantine missing file: {raw}")

        st_before = os.lstat(raw)
        if not raw.is_file():
            raise FileNotFoundError(f"Cannot quarantine non-regular file: {raw}")

        # Canonicalize only after verifying no symlinks/reparse points exist in the path.
        src = Path(os.path.realpath(raw))
        prot_canon, prot_canon_reason = pol.is_protected_path(str(src))
        if prot_canon:
            raise PermissionError(f"Refusing to quarantine canonical protected path {src}: {prot_canon_reason}")

        digest = _sha256_file(src)
        size = st_before.st_size

        # 2. Re-verify file identity immediately before move (TOCTOU mitigation).
        is_link_now, link_reason_now = is_reparse_or_symlink(raw)
        if is_link_now:
            raise PermissionError(f"Target changed into symlink/reparse point before move: {link_reason_now}")
        st_now = os.lstat(raw)
        if (st_now.st_ino, st_now.st_dev, st_now.st_size) != (st_before.st_ino, st_before.st_dev, st_before.st_size):
            raise RuntimeError(f"Target file changed between validation and quarantine: {raw}")

        item_dir = self.vault_dir / action_id
        item_dir.mkdir(parents=True, exist_ok=False)
        # Store with neutral .quarantined suffix so it cannot be executed accidentally.
        vault_payload = item_dir / "payload.quarantined"
        shutil.move(str(src), str(vault_payload))

        meta = {
            "action_id": action_id,
            "original_path": str(src),
            "vault_path": str(vault_payload),
            "sha256": digest,
            "file_size": size,
            "quarantined_at": _utc_now(),
            "evidence": evidence,
        }
        (item_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def restore(self, action_id: str) -> str:
        item_dir = self.vault_dir / action_id
        meta_path = item_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No quarantine metadata found for action {action_id}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vault_payload = Path(meta["vault_path"])
        original = Path(meta["original_path"])
        if not vault_payload.exists():
            raise FileNotFoundError(f"Quarantined payload missing at {vault_payload}")

        actual_sha = _sha256_file(vault_payload)
        if actual_sha != meta["sha256"]:
            raise RuntimeError(f"Quarantine integrity mismatch for {action_id}")

        is_link, link_reason = is_reparse_or_symlink(original.parent)
        if is_link:
            raise PermissionError(f"Refusing to restore into symlink/junction directory: {link_reason}")

        original.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(original):
            raise FileExistsError(f"Destination already exists, refusing to overwrite: {original}")
        shutil.move(str(vault_payload), str(original))
        meta["restored_at"] = _utc_now()
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return str(original)


CommandRunner = Callable[[list[str]], tuple[int, str, str]]


def _default_command_runner(cmd: list[str]) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=15, check=False)
    return proc.returncode, proc.stdout, proc.stderr


class ActionExecutor:
    """Executes and reverts only narrowly scoped, identity-verified reversible host actions."""

    def __init__(
        self,
        *,
        vault: QuarantineVault,
        policy: Optional[SafetyPolicy] = None,
        command_runner: Optional[CommandRunner] = None,
        process_factory: Callable[[int], Any] = psutil.Process,
        platform_name: Optional[str] = None,
        block_ttl_seconds: float = 900.0,
    ) -> None:
        self.vault = vault
        self._policy = policy or SafetyPolicy()
        self._run_cmd = command_runner or _default_command_runner
        self._process_factory = process_factory
        self._platform = platform_name or os.name
        self.block_ttl_seconds = block_ttl_seconds

    def _verify_process_identity(
        self,
        proc: Any,
        *,
        pid: int,
        expected: dict[str, Any],
        enforce_allowlist: bool = True,
    ) -> dict[str, Any]:
        """Verify live process instance matches expected identity (prevents PID reuse attacks)."""
        live_name = ""
        live_exe = ""
        live_ct: Optional[float] = None

        if hasattr(proc, "name") and callable(proc.name):
            try:
                live_name = str(proc.name() or "")
            except (psutil.Error, OSError):
                live_name = ""
        if hasattr(proc, "exe") and callable(proc.exe):
            try:
                live_exe = str(proc.exe() or "")
            except (psutil.Error, OSError):
                live_exe = ""
        if hasattr(proc, "create_time") and callable(proc.create_time):
            try:
                live_ct = float(proc.create_time())
            except (psutil.Error, OSError, TypeError, ValueError):
                live_ct = None

        if enforce_allowlist:
            prot, why = self._policy.is_protected_process(
                pid=pid,
                name=live_name or str(expected.get("name", "")),
                exe_path=live_exe or str(expected.get("exe_path", "")),
            )
            if prot:
                raise PermissionError(f"Executor refused protected process PID {pid}: {why}")

        exp_ct = expected.get("create_time")
        if exp_ct is not None and float(exp_ct) > 0.0 and live_ct is not None and live_ct > 0.0:
            if abs(live_ct - float(exp_ct)) > 1.0:
                raise RuntimeError(
                    f"Process identity mismatch for PID {pid} (PID reused: expected create_time "
                    f"{float(exp_ct):.2f}, live {live_ct:.2f}); aborting."
                )

        exp_name = str(expected.get("name", "")).strip()
        if exp_name and live_name and live_name.casefold() != exp_name.casefold():
            raise RuntimeError(
                f"Process identity mismatch for PID {pid} (PID reused: expected name {exp_name!r}, "
                f"live {live_name!r}); aborting."
            )

        exp_exe = str(expected.get("exe_path", "")).strip()
        if exp_exe and live_exe:
            if SafetyPolicy._norm(live_exe) != SafetyPolicy._norm(exp_exe):
                raise RuntimeError(
                    f"Process identity mismatch for PID {pid} (PID reused: expected exe {exp_exe!r}, "
                    f"live {live_exe!r}); aborting."
                )

        return {
            "pid": pid,
            "name": live_name or exp_name,
            "exe_path": live_exe or exp_exe,
            "create_time": live_ct if live_ct is not None else exp_ct,
        }

    def execute(self, record: ActionRecord) -> ActionRecord:
        action = record.action_type
        if action == "suspend_process":
            pid = int(record.target["pid"])
            proc = self._process_factory(pid)
            verified = self._verify_process_identity(proc, pid=pid, expected=record.target, enforce_allowlist=True)
            proc.suspend()
            record.undo_metadata = verified
            record.status = "executed"
            record.executed_at = _utc_now()
            return record

        if action == "quarantine_file":
            meta = self.vault.quarantine(
                record.target["path"],
                action_id=record.action_id,
                evidence=record.evidence_snapshot,
                policy=self._policy,
            )
            record.undo_metadata = meta
            record.status = "executed"
            record.executed_at = _utc_now()
            return record

        if action == "block_endpoint":
            remote_ip = str(record.target["remote_ip"])
            prot_ip, why_ip = self._policy.is_protected_ip(remote_ip)
            if prot_ip:
                raise PermissionError(f"Executor refused protected IP {remote_ip!r}: {why_ip}")
            rule_name = f"Aurora_TempBlock_{record.action_id}"
            if not _RULE_SAFE_RE.fullmatch(rule_name):
                raise ValueError(f"Unsafe firewall rule name: {rule_name!r}")
            if self._platform != "nt":
                raise OSError("Temporary Windows Firewall endpoint blocks require Windows (nt)")
            cmd = [
                "netsh", "advfirewall", "firewall", "add", "rule",
                f"name={rule_name}",
                "dir=out",
                "action=block",
                f"remoteip={remote_ip}",
                "enable=yes",
            ]
            code, _out, err = self._run_cmd(cmd)
            if code != 0:
                raise RuntimeError(f"netsh failed (exit {code}): {err.strip() or 'admin required'}")
            record.undo_metadata = {"rule_name": rule_name, "remote_ip": remote_ip}
            record.expires_at_epoch = time.time() + self.block_ttl_seconds
            record.status = "executed"
            record.executed_at = _utc_now()
            return record

        raise ValueError(f"Unsupported action_type: {action!r}")

    def undo(self, record: ActionRecord) -> ActionRecord:
        action = record.action_type
        if action == "suspend_process":
            pid = int(record.undo_metadata.get("pid", record.target["pid"]))
            expected = {**record.target, **record.undo_metadata}
            proc = self._process_factory(pid)
            self._verify_process_identity(proc, pid=pid, expected=expected, enforce_allowlist=False)
            proc.resume()
            record.status = "reverted"
            record.reverted_at = _utc_now()
            return record

        if action == "quarantine_file":
            self.vault.restore(record.action_id)
            record.status = "reverted"
            record.reverted_at = _utc_now()
            return record

        if action == "block_endpoint":
            rule_name = str(record.undo_metadata.get("rule_name", f"Aurora_TempBlock_{record.action_id}"))
            if self._platform != "nt":
                raise OSError("Windows Firewall rule removal requires Windows (nt)")
            cmd = ["netsh", "advfirewall", "firewall", "delete", "rule", f"name={rule_name}"]
            code, _out, err = self._run_cmd(cmd)
            if code != 0:
                raise RuntimeError(f"netsh delete failed (exit {code}): {err.strip()}")
            record.status = "reverted"
            record.reverted_at = _utc_now()
            return record

        raise ValueError(f"Unsupported action_type: {action!r}")
