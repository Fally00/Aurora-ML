"""Network connection lifecycle and ownership tracker for host defense."""

from __future__ import annotations

import ipaddress
import logging
import socket
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Optional

import psutil

from aurora.health import ComponentHealth, HealthTracker, get_health_registry

LOGGER = logging.getLogger(__name__)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _classify_ip(ip: str) -> tuple[bool, bool]:
    """Return (is_private, is_loopback) for an IP address string."""
    if not ip:
        return True, False
    try:
        addr = ipaddress.ip_address(ip)
        return (addr.is_private or addr.is_link_local or addr.is_multicast), addr.is_loopback
    except ValueError:
        return False, False


ConnectionKey = tuple[int, str, int, str, int, str]


@dataclass(slots=True)
class ConnectionRecord:
    """Normalized active or recently observed network socket."""

    pid: int
    process_name: str
    protocol: str  # "tcp" | "udp"
    local_addr: str
    local_port: int
    remote_addr: str
    remote_port: int
    status: str
    first_seen: float
    last_seen: float
    is_private_remote: bool = False
    is_loopback: bool = False

    @property
    def key(self) -> ConnectionKey:
        return (
            self.pid,
            self.local_addr,
            self.local_port,
            self.remote_addr,
            self.remote_port,
            self.protocol,
        )

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.last_seen - self.first_seen)

    @property
    def is_outbound_external(self) -> bool:
        return bool(self.remote_addr) and not self.is_private_remote and not self.is_loopback

    def to_dict(self) -> dict[str, Any]:
        return {
            "pid": self.pid,
            "process_name": self.process_name,
            "protocol": self.protocol,
            "local_addr": self.local_addr,
            "local_port": self.local_port,
            "remote_addr": self.remote_addr,
            "remote_port": self.remote_port,
            "status": self.status,
            "duration_seconds": round(self.duration_seconds, 2),
            "is_private_remote": self.is_private_remote,
            "is_loopback": self.is_loopback,
        }


@dataclass(frozen=True, slots=True)
class NetworkEvent:
    """Connection establishment or termination event."""

    kind: str  # "opened" | "closed"
    timestamp: str
    connection: ConnectionRecord


class NetworkTracker:
    """Tracks active inet connections, durations, and per-PID connection bursts."""

    def __init__(
        self,
        *,
        max_connections: int = 2048,
        connection_enumerator: Optional[Callable[[], Iterable[ConnectionRecord]]] = None,
        pid_name_resolver: Optional[Callable[[int], str]] = None,
    ) -> None:
        self._max_connections = max(64, max_connections)
        self._enumerator = connection_enumerator
        self._pid_name_resolver = pid_name_resolver
        self._lock = threading.Lock()
        self._active: dict[ConnectionKey, ConnectionRecord] = {}
        self._initialized = False
        self._dropped_events = 0
        self._access_warned = False
        self._health = HealthTracker("network_tracker")
        get_health_registry().register(self._health)

    @property
    def health(self) -> ComponentHealth:
        return self._health.snapshot()

    @property
    def dropped_events(self) -> int:
        return self._dropped_events

    def get_active_connections(self) -> list[ConnectionRecord]:
        with self._lock:
            return list(self._active.values())

    def get_connections_for_pid(self, pid: int) -> list[ConnectionRecord]:
        with self._lock:
            return [conn for conn in self._active.values() if conn.pid == pid]

    def poll(self, *, pid_names: Optional[dict[int, str]] = None) -> tuple[list[ConnectionRecord], list[NetworkEvent]]:
        """Sample connections, update durations, and emit open/close events."""
        now = time.monotonic()
        try:
            sampled = (
                list(self._enumerator())
                if self._enumerator is not None
                else self._enumerate_psutil(now, pid_names=pid_names or {})
            )
        except psutil.AccessDenied as exc:
            if not self._access_warned:
                LOGGER.warning("Network connection enumeration denied (run elevated for full visibility): %s", exc)
                self._access_warned = True
            self._health.record_degraded("psutil.net_connections access denied", recoverable=True)
            return self.get_active_connections(), []
        except Exception as exc:
            if not self._access_warned:
                LOGGER.warning("Network connection enumeration unavailable: %s", exc)
                self._access_warned = True
            self._health.record_error(exc, recoverable=True)
            return self.get_active_connections(), []

        if len(sampled) > self._max_connections:
            self._dropped_events += len(sampled) - self._max_connections
            sampled = sampled[: self._max_connections]

        current: dict[ConnectionKey, ConnectionRecord] = {}
        events: list[NetworkEvent] = []
        now_iso = _utc_now()

        with self._lock:
            for rec in sampled:
                key = rec.key
                prev = self._active.get(key)
                if prev is not None:
                    rec.first_seen = prev.first_seen
                    rec.last_seen = now
                else:
                    if rec.first_seen <= 0:
                        rec.first_seen = now
                    rec.last_seen = now
                    if self._initialized:
                        events.append(NetworkEvent("opened", now_iso, rec))
                current[key] = rec

            if self._initialized:
                for key, prev in self._active.items():
                    if key not in current:
                        prev.last_seen = now
                        events.append(NetworkEvent("closed", now_iso, prev))

            self._active = current
            self._initialized = True

        self._access_warned = False
        self._health.record_success(
            active_connections=len(current),
            external_connections=sum(1 for c in current.values() if c.is_outbound_external),
            events=len(events),
        )
        return list(current.values()), events

    def _enumerate_psutil(self, now: float, *, pid_names: dict[int, str]) -> list[ConnectionRecord]:
        results: list[ConnectionRecord] = []
        for conn in psutil.net_connections(kind="inet"):
            raddr = conn.raddr
            laddr = conn.laddr
            if not raddr:
                continue  # Ignore unconnected listening sockets for outbound behavior tracking
            remote_ip = raddr.ip
            remote_port = int(raddr.port)
            local_ip = laddr.ip if laddr else ""
            local_port = int(laddr.port) if laddr else 0
            pid = int(conn.pid or 0)
            proto = "tcp" if conn.type == socket.SOCK_STREAM else "udp"
            proc_name = pid_names.get(pid, "")
            if not proc_name and pid > 0:
                if self._pid_name_resolver is not None:
                    proc_name = self._pid_name_resolver(pid)
                else:
                    try:
                        proc_name = psutil.Process(pid).name()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        proc_name = "unknown"
            is_priv, is_loop = _classify_ip(remote_ip)
            results.append(
                ConnectionRecord(
                    pid=pid,
                    process_name=proc_name or "unknown",
                    protocol=proto,
                    local_addr=local_ip,
                    local_port=local_port,
                    remote_addr=remote_ip,
                    remote_port=remote_port,
                    status=str(conn.status or ""),
                    first_seen=now,
                    last_seen=now,
                    is_private_remote=is_priv,
                    is_loopback=is_loop,
                )
            )
        return results
