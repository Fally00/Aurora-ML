"""Process lifecycle, ancestry, resource, and executable-hash telemetry tracker."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

import psutil

from aurora.health import ComponentHealth, HealthTracker, get_health_registry
from aurora.telemetry.win_procs import WinCpuDeltaTracker, snapshot_windows_processes

LOGGER = logging.getLogger(__name__)
_REAL_PROCESS_ITER = psutil.process_iter


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class ProcessRecord:
    """Normalized host process observation."""

    pid: int
    ppid: int
    name: str
    exe_path: str = ""
    parent_name: str = ""
    create_time: float = 0.0
    cpu_percent: float = 0.0
    memory_rss_mb: float = 0.0
    num_threads: int = 0
    num_handles: Optional[int] = None
    exe_sha256: Optional[str] = None
    ancestry: list[str] = field(default_factory=list)
    cmdline_summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "ppid": self.ppid,
            "name": self.name,
            "exe_path": self.exe_path,
            "parent_name": self.parent_name,
            "create_time": self.create_time,
            "cpu_percent": round(self.cpu_percent, 2),
            "memory_rss_mb": round(self.memory_rss_mb, 2),
            "num_threads": self.num_threads,
            "num_handles": self.num_handles,
            "exe_sha256": self.exe_sha256,
            "ancestry": list(self.ancestry),
            "cmdline_summary": self.cmdline_summary,
        }


@dataclass(frozen=True, slots=True)
class ProcessLifecycleEvent:
    """Process start or termination event emitted by ProcessTracker."""

    kind: str  # "started" | "terminated"
    timestamp: str
    record: ProcessRecord


class _BoundedHashCache:
    """LRU cache for executable SHA-256 keyed by (normalized_path, size, mtime_ns)."""

    def __init__(self, max_entries: int = 512, max_file_bytes: int = 32 * 1024 * 1024) -> None:
        self._max_entries = max_entries
        self._max_file_bytes = max_file_bytes
        self._cache: OrderedDict[tuple[str, int, int], Optional[str]] = OrderedDict()
        self._lock = threading.Lock()

    def hash_file(self, path: str) -> Optional[str]:
        if not path:
            return None
        try:
            st = os.stat(path)
        except OSError:
            return None
        if st.st_size <= 0 or st.st_size > self._max_file_bytes:
            return None
        key = (os.path.normcase(path), st.st_size, st.st_mtime_ns)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        digest: Optional[str] = None
        try:
            hasher = hashlib.sha256()
            with open(path, "rb") as handle:
                for chunk in iter(lambda: handle.read(256 * 1024), b""):
                    hasher.update(chunk)
            digest = hasher.hexdigest()
        except OSError:
            digest = None
        with self._lock:
            self._cache[key] = digest
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return digest


_SECRET_FLAGS: frozenset[str] = frozenset({
    "-p", "--password", "--passwd", "--pwd", "--pass",
    "--token", "--access-token", "--auth-token", "--refresh-token",
    "--api-key", "--apikey", "--api_key",
    "--secret", "--client-secret", "--secret-key",
    "--auth", "--bearer", "--private-key", "--connection-string", "--dsn",
})

_SECRET_INLINE_KV_RE = re.compile(
    r"(?i)\b(password|passwd|pwd|token|access[_-]?token|api[_-]?key|apikey|secret|client[_-]?secret|"
    r"authorization|bearer|private[_-]?key|connection[_-]?string)\s*([=:])\s*(\"[^\"]*\"|'[^']*'|[^\s,;]+)"
)
_AUTH_HEADER_RE = re.compile(r"(?i)(authorization\s*:\s*(?:bearer|basic|token)\s+)[^\s\"']+")
_BEARER_VALUE_RE = re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._\-+/=]{8,}")
_URL_CREDS_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s:@]+:[^/\s@]+)(@)")
_KNOWN_TOKEN_RE = re.compile(r"\b(?:AIza[0-9A-Za-z\-_]{20,}|gh[pousr]_[0-9A-Za-z]{20,}|sk-[0-9A-Za-z\-_]{16,}|AQ\.[0-9A-Za-z\-_]{20,})\b")


def _redact_cmdline_tokens(tokens: list[str]) -> list[str]:
    """Redact credential values following secret-bearing flags or embedded in arguments."""
    redacted: list[str] = []
    redact_next = False
    for raw in tokens:
        tok = str(raw)
        if redact_next:
            redacted.append("[REDACTED]")
            redact_next = False
            continue
        low = tok.lower()
        if low in _SECRET_FLAGS:
            redacted.append(tok)
            redact_next = True
            continue
        # Handle --flag=value / /password:value forms
        eq_idx = tok.find("=")
        if eq_idx > 0 and tok[:eq_idx].lower() in _SECRET_FLAGS:
            redacted.append(f"{tok[:eq_idx]}=[REDACTED]")
            continue
        redacted.append(tok)
    return redacted


def _sanitize_cmdline(cmdline: Any, max_len: int = 160) -> str:
    """Produce a bounded, credential-redacted summary of executable arguments."""
    if not cmdline:
        return ""
    if isinstance(cmdline, (list, tuple)):
        parts = _redact_cmdline_tokens([str(part) for part in cmdline[:12]])
        text = " ".join(parts)
    else:
        parts = _redact_cmdline_tokens(str(cmdline).split()[:12])
        text = " ".join(parts)

    text = _URL_CREDS_RE.sub(r"\1[REDACTED]\3", text)
    text = _AUTH_HEADER_RE.sub(r"\1[REDACTED]", text)
    text = _SECRET_INLINE_KV_RE.sub(r"\1\2[REDACTED]", text)
    text = _BEARER_VALUE_RE.sub(r"\1 [REDACTED]", text)
    text = _KNOWN_TOKEN_RE.sub("[REDACTED]", text)
    return text[:max_len]


class ProcessTracker:
    """Tracks live processes, ancestry, and lifecycle transitions with low overhead."""

    def __init__(
        self,
        *,
        max_tracked: int = 1024,
        hash_new_executables: bool = True,
        process_enumerator: Optional[Callable[[], Iterable[ProcessRecord]]] = None,
    ) -> None:
        self._max_tracked = max(32, max_tracked)
        self._hash_new_executables = hash_new_executables
        self._enumerator = process_enumerator
        self._hash_cache = _BoundedHashCache()
        self._lock = threading.Lock()
        self._active: dict[int, ProcessRecord] = {}
        self._initialized = False
        self._dropped_events = 0
        self._win_cpu_sampler = WinCpuDeltaTracker()
        self._meta_cache: dict[tuple[int, int], tuple[str, str]] = {}
        self._health = HealthTracker("process_tracker")
        get_health_registry().register(self._health)

    @property
    def health(self) -> ComponentHealth:
        return self._health.snapshot()

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    def get_active_processes(self) -> list[ProcessRecord]:
        with self._lock:
            return list(self._active.values())

    def get_process(self, pid: int) -> Optional[ProcessRecord]:
        with self._lock:
            return self._active.get(pid)

    def hash_executable(self, path: str) -> Optional[str]:
        return self._hash_cache.hash_file(path)

    def poll(self) -> tuple[list[ProcessRecord], list[ProcessLifecycleEvent]]:
        """Sample processes once, update state, and return (active, lifecycle_events)."""
        started_at = time.monotonic()
        try:
            records = (
                list(self._enumerator())
                if self._enumerator is not None
                else self._enumerate_psutil()
            )
        except Exception as exc:
            LOGGER.warning("Process enumeration failed: %s", exc)
            self._health.record_error(exc, recoverable=True)
            return self.get_active_processes(), []

        if len(records) > self._max_tracked:
            self._dropped_events += len(records) - self._max_tracked
            records = records[: self._max_tracked]

        by_pid: dict[int, ProcessRecord] = {rec.pid: rec for rec in records}

        # Populate parent names and ancestry chains up to depth 5.
        for rec in by_pid.values():
            parent = by_pid.get(rec.ppid)
            if parent is not None and not rec.parent_name:
                rec.parent_name = parent.name
            chain: list[str] = []
            cursor_pid = rec.ppid
            seen = {rec.pid}
            for _ in range(5):
                if cursor_pid in seen or cursor_pid not in by_pid:
                    break
                seen.add(cursor_pid)
                ancestor = by_pid[cursor_pid]
                chain.append(ancestor.name)
                cursor_pid = ancestor.ppid
            rec.ancestry = chain

        events: list[ProcessLifecycleEvent] = []
        now_iso = _utc_now()
        with self._lock:
            if self._initialized:
                # Newly started processes (or PID reuse with different create_time)
                for pid, rec in by_pid.items():
                    prev = self._active.get(pid)
                    if prev is None or (
                        rec.create_time > 0
                        and prev.create_time > 0
                        and abs(rec.create_time - prev.create_time) > 1.0
                    ):
                        if self._hash_new_executables and rec.exe_path and rec.exe_sha256 is None:
                            rec.exe_sha256 = self._hash_cache.hash_file(rec.exe_path)
                        events.append(ProcessLifecycleEvent("started", now_iso, rec))
                    elif prev.exe_sha256 is not None and rec.exe_sha256 is None:
                        rec.exe_sha256 = prev.exe_sha256

                # Terminated processes
                for pid, prev in self._active.items():
                    if pid not in by_pid:
                        events.append(ProcessLifecycleEvent("terminated", now_iso, prev))
            self._active = by_pid
            self._initialized = True

        self._health.record_success(
            process_count=len(by_pid),
            lifecycle_events=len(events),
            latency_ms=round((time.monotonic() - started_at) * 1000.0, 2),
        )
        return list(by_pid.values()), events

    def _enumerate_psutil(self) -> list[ProcessRecord]:
        logical_cpus = max(psutil.cpu_count(logical=True) or 1, 1)
        win_entries = snapshot_windows_processes() if psutil.process_iter is _REAL_PROCESS_ITER else None
        if win_entries is not None:
            cpu_pcts = self._win_cpu_sampler.compute_cpu_percents(win_entries, logical_cpus=logical_cpus)
            records: list[ProcessRecord] = []
            next_meta: dict[tuple[int, int], tuple[str, str]] = {}
            for entry in win_entries:
                if entry.pid == 0 or entry.name.casefold() == "system idle process":
                    continue
                meta_key = (entry.pid, int(entry.create_time))
                cached = self._meta_cache.get(meta_key)
                if cached is not None:
                    exe_path, cmdline_summary = cached
                else:
                    exe_path = ""
                    cmdline_summary = ""
                    try:
                        proc = psutil.Process(entry.pid)
                    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                        proc = None
                    if proc is not None:
                        try:
                            exe_path = proc.exe() or ""
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                            exe_path = ""
                        try:
                            cmdline_summary = _sanitize_cmdline(proc.cmdline())
                        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, OSError):
                            cmdline_summary = ""
                next_meta[meta_key] = (exe_path, cmdline_summary)
                records.append(
                    ProcessRecord(
                        pid=entry.pid,
                        ppid=entry.ppid,
                        name=entry.name,
                        exe_path=exe_path,
                        create_time=entry.create_time,
                        cpu_percent=cpu_pcts.get(entry.pid, 0.0),
                        memory_rss_mb=entry.rss_mb,
                        num_threads=entry.num_threads,
                        num_handles=entry.num_handles,
                        cmdline_summary=cmdline_summary,
                    )
                )
            self._meta_cache = next_meta
            return records

        attrs = ["pid", "ppid", "name", "exe", "create_time", "cpu_percent", "memory_info", "num_threads", "cmdline"]
        if os.name == "nt":
            attrs.append("num_handles")
        records = []
        for proc in psutil.process_iter(attrs):
            try:
                info = proc.info
                pid = int(info["pid"])
                name = info.get("name") or "unknown"
                if pid == 0 or name.casefold() == "system idle process":
                    continue
                mem_info = info.get("memory_info")
                rss_mb = (mem_info.rss / (1024 ** 2)) if mem_info is not None else 0.0
                cpu_pct = min(max((info.get("cpu_percent") or 0.0) / logical_cpus, 0.0), 100.0)
                records.append(
                    ProcessRecord(
                        pid=pid,
                        ppid=int(info.get("ppid") or 0),
                        name=name,
                        exe_path=info.get("exe") or "",
                        create_time=float(info.get("create_time") or 0.0),
                        cpu_percent=cpu_pct,
                        memory_rss_mb=rss_mb,
                        num_threads=int(info.get("num_threads") or 0),
                        num_handles=info.get("num_handles"),
                        cmdline_summary=_sanitize_cmdline(info.get("cmdline")),
                    )
                )
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
        return records
