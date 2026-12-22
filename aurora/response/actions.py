"""Reversible host containment actions: process suspend, file quarantine vault, temp IP block."""

from __future__ import annotations

import getpass
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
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


def _restrict_path_mode(path: Path, mode: int, *, is_dir: bool = False) -> bool:
    """Apply restrictive owner-only ACLs on Windows (icacls) and POSIX (chmod)."""
    if os.name != "nt":
        try:
            os.chmod(path, mode)
            return True
        except OSError as exc:
            LOGGER.debug("POSIX chmod failed on %s: %s", path, exc)
            return False

    # Windows: strip inherited broad permissions and grant full control only to current user + SYSTEM.
    user = os.environ.get("USERNAME", "").strip() or getpass.getuser()
    if not user:
        return False
    perm = "(OI)(CI)F" if is_dir else "F"
    try:
        proc = subprocess.run(
            [
                "icacls",
                str(path),
                "/inheritance:r",
                "/grant:r",
                f"{user}:{perm}",
                "/grant:r",
                f"SYSTEM:{perm}",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0:
            LOGGER.debug("icacls ACL restriction returned %d on %s: %s", proc.returncode, path, proc.stderr.strip())
            return False
        return True
    except (OSError, subprocess.SubprocessError) as exc:
        LOGGER.debug("icacls ACL restriction failed on %s: %s", path, exc)
        return False


def _metadata_hmac(key: bytes, meta: dict[str, Any]) -> str:
    """Compute canonical HMAC-SHA256 over immutable quarantine restoration fields."""
    signed_fields = {
        "action_id": str(meta.get("action_id", "")),
        "original_path": str(meta.get("original_path", "")),
        "vault_path": str(meta.get("vault_path", "")),
        "sha256": str(meta.get("sha256", "")),
        "file_size": int(meta.get("file_size", 0)),
        "quarantined_at": str(meta.get("quarantined_at", "")),
    }
    canonical = json.dumps(signed_fields, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hmac.new(key, canonical, hashlib.sha256).hexdigest()


def _is_within_dir(target: Path, parent: Path) -> bool:
    """Return True iff resolved ``target`` is strictly contained within resolved ``parent``."""
    try:
        target.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


class QuarantineVault:
    """Controlled, hash-verified, HMAC-authenticated, symlink-safe quarantine vault."""

    def __init__(
        self,
        vault_dir: str | Path,
        *,
        policy: Optional[SafetyPolicy] = None,
        hmac_key: Optional[bytes] = None,
    ) -> None:
        self.vault_dir = Path(vault_dir)
        self._policy = policy or SafetyPolicy()
        self._explicit_key = hmac_key

    def _get_or_create_key(self) -> bytes:
        if self._explicit_key is not None:
            return self._explicit_key
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        _restrict_path_mode(self.vault_dir, 0o700, is_dir=True)
        key_path = self.vault_dir / ".vault_key"
        if key_path.exists():
            is_link, why = is_reparse_or_symlink(key_path)
            if is_link:
                raise PermissionError(f"Refusing symlinked vault key: {why}")
            return bytes.fromhex(key_path.read_text(encoding="utf-8").strip())
        key = secrets.token_bytes(32)
        key_path.write_text(key.hex(), encoding="utf-8")
        _restrict_path_mode(key_path, 0o600, is_dir=False)
        return key

    def quarantine(
        self,
        file_path: str | Path,
        *,
        action_id: str,
        evidence: dict[str, Any],
        policy: Optional[SafetyPolicy] = None,
    ) -> dict[str, Any]:
        if not _RULE_SAFE_RE.fullmatch(action_id):
            raise ValueError(f"Unsafe quarantine action_id: {action_id!r}")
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

        # 2. Re-verify file identity (including mtime_ns) immediately before move (TOCTOU guard).
        is_link_now, link_reason_now = is_reparse_or_symlink(raw)
        if is_link_now:
            raise PermissionError(f"Target changed into symlink/reparse point before move: {link_reason_now}")
        st_now = os.lstat(raw)
        if (
            st_now.st_ino,
            st_now.st_dev,
            st_now.st_size,
            st_now.st_mtime_ns,
        ) != (
            st_before.st_ino,
            st_before.st_dev,
            st_before.st_size,
            st_before.st_mtime_ns,
        ):
            raise RuntimeError(f"Target file changed between validation and quarantine: {raw}")

        self.vault_dir.mkdir(parents=True, exist_ok=True)
        _restrict_path_mode(self.vault_dir, 0o700, is_dir=True)
        vault_key = self._get_or_create_key()
        item_dir = self.vault_dir / action_id
        item_dir.mkdir(parents=True, exist_ok=False)
        _restrict_path_mode(item_dir, 0o700, is_dir=True)
        # Store with neutral .quarantined suffix so it cannot be executed accidentally.
        vault_payload = item_dir / "payload.quarantined"
        shutil.move(str(src), str(vault_payload))
        _restrict_path_mode(vault_payload, 0o600, is_dir=False)

        # 3. Finding F: verify post-move payload hash matches pre-move hash!
        post_move_sha = _sha256_file(vault_payload)
        if post_move_sha != digest:
            # Record quarantined forensic artifact with actual hash, then surface race error.
            meta_err = {
                "action_id": action_id,
                "original_path": str(src),
                "vault_path": str(vault_payload.resolve()),
                "sha256": post_move_sha,
                "expected_pre_move_sha256": digest,
                "file_size": vault_payload.stat().st_size,
                "quarantined_at": _utc_now(),
                "modified_during_move": True,
                "evidence": evidence,
            }
            meta_err["meta_hmac"] = _metadata_hmac(vault_key, meta_err)
            meta_file = item_dir / "metadata.json"
            meta_file.write_text(json.dumps(meta_err, indent=2), encoding="utf-8")
            _restrict_path_mode(meta_file, 0o600, is_dir=False)
            raise RuntimeError(f"Target file modified in-place during quarantine move: {raw}")

        meta = {
            "action_id": action_id,
            "original_path": str(src),
            "vault_path": str(vault_payload.resolve()),
            "sha256": post_move_sha,
            "file_size": size,
            "quarantined_at": _utc_now(),
            "evidence": evidence,
        }
        meta["meta_hmac"] = _metadata_hmac(vault_key, meta)
        meta_file = item_dir / "metadata.json"
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        _restrict_path_mode(meta_file, 0o600, is_dir=False)
        return meta

    def restore(
        self,
        action_id: str,
        *,
        expected_original_path: Optional[str | Path] = None,
        policy: Optional[SafetyPolicy] = None,
    ) -> str:
        """Restore a quarantined payload after HMAC, authoritative-target, and policy checks."""
        if not _RULE_SAFE_RE.fullmatch(action_id):
            raise ValueError(f"Unsafe quarantine action_id: {action_id!r}")
        pol = policy or self._policy

        vault_root = self.vault_dir.resolve()
        item_dir = (self.vault_dir / action_id).resolve()
        if not _is_within_dir(item_dir, vault_root):
            raise PermissionError(f"Quarantine item escapes vault directory: {action_id!r}")

        meta_path = item_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"No quarantine metadata found for action {action_id}")
        is_meta_link, meta_link_why = is_reparse_or_symlink(meta_path)
        if is_meta_link:
            raise PermissionError(f"Refusing symlink quarantine metadata: {meta_link_why}")

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError(f"Malformed quarantine metadata for {action_id}")
        if str(meta.get("action_id", "")) != action_id:
            raise PermissionError(f"Quarantine metadata action_id mismatch for {action_id}")

        # 0. Authenticate quarantine metadata with vault HMAC key!
        recorded_hmac = str(meta.get("meta_hmac", "")).strip()
        if not recorded_hmac:
            raise PermissionError(f"Quarantine metadata missing HMAC signature for {action_id}")
        vault_key = self._get_or_create_key()
        expected_hmac = _metadata_hmac(vault_key, meta)
        if not hmac.compare_digest(recorded_hmac, expected_hmac):
            raise PermissionError(f"Quarantine metadata HMAC authentication failed for {action_id}")

        # 1. Independently validate vault_path containment inside this item's vault directory!
        expected_payload = (item_dir / "payload.quarantined").resolve()
        recorded_vault_raw = str(meta.get("vault_path", "")).strip()
        if not recorded_vault_raw:
            raise ValueError(f"Missing vault_path in quarantine metadata for {action_id}")
        recorded_payload = Path(recorded_vault_raw)
        is_vp_link, vp_link_why = is_reparse_or_symlink(recorded_payload)
        if is_vp_link:
            raise PermissionError(f"Refusing symlink vault payload: {vp_link_why}")
        if not _is_within_dir(recorded_payload, vault_root) or recorded_payload.resolve() != expected_payload:
            raise PermissionError(f"Untrusted vault_path outside quarantine vault rejected: {recorded_vault_raw!r}")
        if not expected_payload.exists() or not expected_payload.is_file():
            raise FileNotFoundError(f"Quarantined payload missing at {expected_payload}")

        # 2. Independently validate original_path against authoritative ActionRecord target & SafetyPolicy!
        original_raw = str(meta.get("original_path", "")).strip()
        if not original_raw:
            raise ValueError(f"Missing original_path in quarantine metadata for {action_id}")
        if expected_original_path is not None:
            norm_meta = SafetyPolicy._norm(original_raw)
            norm_auth = SafetyPolicy._norm(str(expected_original_path))
            if norm_meta != norm_auth:
                raise PermissionError(
                    f"Quarantine metadata original_path ({original_raw!r}) does not match "
                    f"authoritative ActionRecord target ({str(expected_original_path)!r})"
                )
        original = Path(original_raw)
        is_orig_link, orig_link_why = is_reparse_or_symlink(original)
        if is_orig_link:
            raise PermissionError(f"Refusing to restore to symlink/junction target: {orig_link_why}")
        prot, prot_why = pol.is_protected_path(str(original))
        if prot:
            raise PermissionError(f"Refusing to restore into protected path {original}: {prot_why}")

        # 3. Verify SHA-256 integrity of payload before moving.
        expected_sha = str(meta.get("sha256", "")).strip()
        actual_sha = _sha256_file(expected_payload)
        if not expected_sha or actual_sha != expected_sha:
            raise RuntimeError(f"Quarantine integrity mismatch for {action_id}")

        original.parent.mkdir(parents=True, exist_ok=True)
        if os.path.lexists(original):
            raise FileExistsError(f"Destination already exists, refusing to overwrite: {original}")
        shutil.move(str(expected_payload), str(original))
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
        """Fail-closed live process instance identity check (prevents PID reuse & access-denied bypass)."""
        live_name: Optional[str] = None
        live_exe: Optional[str] = None
        live_ct: Optional[float] = None

        if hasattr(proc, "name") and callable(proc.name):
            try:
                val = str(proc.name() or "").strip()
                live_name = val or None
            except (psutil.Error, OSError):
                live_name = None
        if hasattr(proc, "exe") and callable(proc.exe):
            try:
                val = str(proc.exe() or "").strip()
                live_exe = val or None
            except (psutil.Error, OSError):
                live_exe = None
        if hasattr(proc, "create_time") and callable(proc.create_time):
            try:
                ct_val = float(proc.create_time())
                live_ct = ct_val if ct_val > 0.0 else None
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

        # Fail CLOSED: if an expected identity attribute was recorded, live retrieval
        # MUST succeed and match — unavailable/access-denied attributes NEVER pass!
        exp_ct = expected.get("create_time")
        if exp_ct is not None and float(exp_ct) > 0.0:
            if live_ct is None:
                raise RuntimeError(
                    f"Cannot verify live create_time for PID {pid} (access denied or unavailable); aborting fail-closed."
                )
            if abs(live_ct - float(exp_ct)) > 1.0:
                raise RuntimeError(
                    f"Process identity mismatch for PID {pid} (PID reused: expected create_time "
                    f"{float(exp_ct):.2f}, live {live_ct:.2f}); aborting."
                )

        exp_name = str(expected.get("name", "")).strip()
        if exp_name:
            if live_name is None:
                raise RuntimeError(
                    f"Cannot verify live process name for PID {pid} (access denied or unavailable); aborting fail-closed."
                )
            if live_name.casefold() != exp_name.casefold():
                raise RuntimeError(
                    f"Process identity mismatch for PID {pid} (PID reused: expected name {exp_name!r}, "
                    f"live {live_name!r}); aborting."
                )

        exp_exe = str(expected.get("exe_path", "")).strip()
        if exp_exe:
            if live_exe is None:
                raise RuntimeError(
                    f"Cannot verify live exe_path for PID {pid} (access denied or unavailable); aborting fail-closed."
                )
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
            self.vault.restore(
                record.action_id,
                expected_original_path=record.target.get("path"),
                policy=self._policy,
            )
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
