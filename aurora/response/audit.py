"""Append-only, SHA-256 hash-chained audit trail for all response decisions and actions."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
_GENESIS_HASH = "0" * 64


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(frozen=True)
class AuditEntry:
    """Single tamper-evident audit record."""

    event_type: str  # mode_change | abstain | pending | execute | undo | deny | emergency_disable | error
    mode: str
    summary: str
    incident_id: str = ""
    action_id: str = ""
    action_type: str = ""
    actor: str = "aurora"
    details: dict[str, Any] = field(default_factory=dict)
    entry_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=_utc_now)
    prev_hash: str = _GENESIS_HASH
    entry_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "event_type": self.event_type,
            "mode": self.mode,
            "actor": self.actor,
            "incident_id": self.incident_id,
            "action_id": self.action_id,
            "action_type": self.action_type,
            "summary": self.summary,
            "details": dict(self.details),
            "prev_hash": self.prev_hash,
            "entry_hash": self.entry_hash,
        }


def _compute_entry_hash(payload: Mapping[str, Any]) -> str:
    canonical = {k: v for k, v in payload.items() if k != "entry_hash"}
    raw = json.dumps(canonical, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class AuditLog:
    """Thread-safe JSONL audit log with verifiable SHA-256 hash chaining."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._last_hash = _GENESIS_HASH
        self._load_tail_hash()

    def _load_tail_hash(self) -> None:
        if not self.path.exists():
            return
        try:
            last_line = ""
            with self.path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    stripped = line.strip()
                    if stripped:
                        last_line = stripped
            if last_line:
                record = json.loads(last_line)
                self._last_hash = str(record.get("entry_hash", _GENESIS_HASH))
        except (OSError, ValueError) as exc:
            LOGGER.warning("Could not read existing audit log tail at %s: %s", self.path, exc)

    def append(
        self,
        *,
        event_type: str,
        mode: str,
        summary: str,
        incident_id: str = "",
        action_id: str = "",
        action_type: str = "",
        actor: str = "aurora",
        details: Mapping[str, Any] | None = None,
    ) -> AuditEntry:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            base = AuditEntry(
                event_type=event_type,
                mode=mode,
                summary=summary,
                incident_id=incident_id,
                action_id=action_id,
                action_type=action_type,
                actor=actor,
                details=dict(details or {}),
                prev_hash=self._last_hash,
            )
            payload = base.to_dict()
            digest = _compute_entry_hash(payload)
            payload["entry_hash"] = digest
            entry = AuditEntry(
                event_type=base.event_type,
                mode=base.mode,
                summary=base.summary,
                incident_id=base.incident_id,
                action_id=base.action_id,
                action_type=base.action_type,
                actor=base.actor,
                details=base.details,
                entry_id=base.entry_id,
                timestamp=base.timestamp,
                prev_hash=base.prev_hash,
                entry_hash=digest,
            )
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
            if os.name != "nt":
                try:
                    os.chmod(self.path, 0o600)
                except OSError:
                    pass
            self._last_hash = digest
            return entry

    def read_recent(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.path.exists() or limit <= 0:
            return []
        with self._lock:
            entries: list[dict[str, Any]] = []
            try:
                with self.path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        stripped = line.strip()
                        if stripped:
                            entries.append(json.loads(stripped))
            except (OSError, ValueError) as exc:
                LOGGER.warning("Failed reading audit log %s: %s", self.path, exc)
                return []
            return list(reversed(entries[-limit:]))

    def verify_chain(self) -> tuple[bool, int, str]:
        """Verify integrity of the entire SHA-256 chain. Returns (ok, count, message)."""
        if not self.path.exists():
            return True, 0, "empty"
        prev = _GENESIS_HASH
        count = 0
        with self._lock:
            try:
                with self.path.open("r", encoding="utf-8") as handle:
                    for line_no, line in enumerate(handle, start=1):
                        stripped = line.strip()
                        if not stripped:
                            continue
                        record = json.loads(stripped)
                        if record.get("prev_hash") != prev:
                            return False, count, f"prev_hash broken at line {line_no}"
                        expected = _compute_entry_hash(record)
                        if record.get("entry_hash") != expected:
                            return False, count, f"entry_hash mismatch at line {line_no}"
                        prev = expected
                        count += 1
            except (OSError, ValueError) as exc:
                return False, count, f"read error: {exc}"
        return True, count, "verified"
