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
    """Controlled, hash-verified, reversible file quarantine vault."""

    def __init__(self, vault_dir: str | Path) -> None:
        self.vault_dir = Path(vault_dir)

    def quarantine(self, file_path: str | Path, *, action_id: str, evidence: dict[str, Any]) -> dict[str, Any]:
        src = Path(file_path).resolve()
        if not src.exists() or not src.is_file():
            raise FileNotFoundError(f"Cannot quarantine missing file: {src}")
        digest = _sha256_file(src)
        size = src.stat().st_size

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

        original.parent.mkdir(parents=True, exist_ok=True)
        if original.exists():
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
    """Executes and reverts only narrowly scoped, reversible host actions."""

    def __init__(
        self,
        *,
        vault: QuarantineVault,
        command_runner: Optional[CommandRunner] = None,
        process_factory: Callable[[int], Any] = psutil.Process,
        platform_name: Optional[str] = None,
        block_ttl_seconds: float = 900.0,
    ) -> None:
        self.vault = vault
        self._run_cmd = command_runner or _default_command_runner
        self._process_factory = process_factory
        self._platform = platform_name or os.name
        self.block_ttl_seconds = block_ttl_seconds

    def execute(self, record: ActionRecord) -> ActionRecord:
        action = record.action_type
        if action == "suspend_process":
            pid = int(record.target["pid"])
            proc = self._process_factory(pid)
            proc.suspend()
            record.undo_metadata = {"pid": pid, "name": record.target.get("name", "")}
            record.status = "executed"
            record.executed_at = _utc_now()
            return record

        if action == "quarantine_file":
            meta = self.vault.quarantine(
                record.target["path"],
                action_id=record.action_id,
                evidence=record.evidence_snapshot,
            )
            record.undo_metadata = meta
            record.status = "executed"
            record.executed_at = _utc_now()
            return record

        if action == "block_endpoint":
            remote_ip = str(record.target["remote_ip"])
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
            proc = self._process_factory(pid)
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
