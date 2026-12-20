"""Thread-safe health, liveness, and diagnostic registry for Aurora components.

A dead or silent sensor must never look healthy. Every component reports:
- ``state``: starting | healthy | degraded | stopped | failed
- ``running`` / ``stopped`` booleans
- ``last_success_at`` (monotonic and UTC ISO timestamps)
- ``last_error`` and ``error_count``
- ``recoverable`` flag and ``details`` map (queue depth, drops, etc.)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional

HealthState = Literal["starting", "healthy", "degraded", "stopped", "failed"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class ComponentHealth:
    """Point-in-time health snapshot of a single Aurora subsystem."""

    name: str
    state: HealthState = "starting"
    running: bool = False
    stopped: bool = False
    last_success_at: Optional[str] = None
    last_success_monotonic: Optional[float] = None
    last_error: Optional[str] = None
    last_error_at: Optional[str] = None
    error_count: int = 0
    recoverable: bool = True
    details: dict[str, Any] = field(default_factory=dict)

    def is_stale(self, max_age_seconds: float, *, now: Optional[float] = None) -> bool:
        """Return True if a running component has not succeeded recently."""
        if not self.running or self.stopped:
            return False
        if self.last_success_monotonic is None:
            return False
        current = time.monotonic() if now is None else now
        return (current - self.last_success_monotonic) > max_age_seconds

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state,
            "running": self.running,
            "stopped": self.stopped,
            "last_success_at": self.last_success_at,
            "last_error": self.last_error,
            "last_error_at": self.last_error_at,
            "error_count": self.error_count,
            "recoverable": self.recoverable,
            "details": dict(self.details),
        }


class HealthTracker:
    """Thread-safe state tracker owned by a single component."""

    def __init__(self, name: str) -> None:
        self._lock = threading.Lock()
        self._health = ComponentHealth(name=name)

    @property
    def name(self) -> str:
        return self._health.name

    def mark_starting(self, **details: Any) -> None:
        with self._lock:
            self._health.state = "starting"
            self._health.running = True
            self._health.stopped = False
            self._health.details.update(details)

    def record_success(self, **details: Any) -> None:
        with self._lock:
            self._health.running = True
            self._health.stopped = False
            if self._health.state in {"starting", "failed", "degraded", "stopped"}:
                self._health.state = "healthy"
            self._health.last_success_at = _utc_now()
            self._health.last_success_monotonic = time.monotonic()
            self._health.recoverable = True
            if details:
                self._health.details.update(details)

    def record_degraded(self, reason: str, *, recoverable: bool = True, **details: Any) -> None:
        with self._lock:
            self._health.state = "degraded"
            self._health.last_error = reason
            self._health.last_error_at = _utc_now()
            self._health.error_count += 1
            self._health.recoverable = recoverable
            if details:
                self._health.details.update(details)

    def record_error(
        self,
        error: BaseException | str,
        *,
        recoverable: bool = True,
        fatal: bool = False,
        **details: Any,
    ) -> None:
        message = f"{type(error).__name__}: {error}" if isinstance(error, BaseException) else str(error)
        with self._lock:
            self._health.last_error = message
            self._health.last_error_at = _utc_now()
            self._health.error_count += 1
            self._health.recoverable = recoverable and not fatal
            if fatal:
                self._health.state = "failed"
                self._health.running = False
                self._health.stopped = True
            elif self._health.state != "failed":
                self._health.state = "degraded"
            if details:
                self._health.details.update(details)

    def mark_stopped(self, **details: Any) -> None:
        with self._lock:
            if self._health.state != "failed":
                self._health.state = "stopped"
            self._health.running = False
            self._health.stopped = True
            if details:
                self._health.details.update(details)

    def snapshot(self, *, stale_after_seconds: Optional[float] = None) -> ComponentHealth:
        with self._lock:
            snap = ComponentHealth(
                name=self._health.name,
                state=self._health.state,
                running=self._health.running,
                stopped=self._health.stopped,
                last_success_at=self._health.last_success_at,
                last_success_monotonic=self._health.last_success_monotonic,
                last_error=self._health.last_error,
                last_error_at=self._health.last_error_at,
                error_count=self._health.error_count,
                recoverable=self._health.recoverable,
                details=dict(self._health.details),
            )
        if (
            stale_after_seconds is not None
            and snap.state == "healthy"
            and snap.is_stale(stale_after_seconds)
        ):
            snap.state = "degraded"
            snap.details["stale"] = True
        return snap


class HealthRegistry:
    """Central registry of component trackers for CLI, UI, and diagnostics."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._trackers: dict[str, HealthTracker] = {}

    def get(self, name: str) -> HealthTracker:
        with self._lock:
            tracker = self._trackers.get(name)
            if tracker is None:
                tracker = HealthTracker(name)
                self._trackers[name] = tracker
            return tracker

    def register(self, tracker: HealthTracker) -> HealthTracker:
        with self._lock:
            self._trackers[tracker.name] = tracker
        return tracker

    def snapshot_all(self, *, stale_after_seconds: Optional[float] = None) -> dict[str, ComponentHealth]:
        with self._lock:
            items = list(self._trackers.items())
        return {
            name: tracker.snapshot(stale_after_seconds=stale_after_seconds)
            for name, tracker in items
        }

    def overall_state(self, *, stale_after_seconds: Optional[float] = None) -> HealthState:
        snapshots = self.snapshot_all(stale_after_seconds=stale_after_seconds)
        if not snapshots:
            return "starting"
        states = {snap.state for snap in snapshots.values()}
        if "failed" in states:
            return "failed"
        if "degraded" in states:
            return "degraded"
        if "healthy" in states:
            return "healthy"
        if states == {"stopped"}:
            return "stopped"
        return "starting"

    def reset(self) -> None:
        with self._lock:
            self._trackers.clear()


_GLOBAL_REGISTRY = HealthRegistry()


def get_health_registry() -> HealthRegistry:
    return _GLOBAL_REGISTRY
