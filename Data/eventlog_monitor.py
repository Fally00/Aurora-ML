"""Passive Windows Event Log subscriptions for log-clear events."""

from __future__ import annotations

import ctypes
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from aurora.health import ComponentHealth, HealthTracker, get_health_registry


LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LogClearEvent:
    channel: str
    event_id: int


@dataclass(frozen=True, slots=True)
class SecurityEventRecord:
    """Structured Windows Event Log security/persistence observation."""

    channel: str
    event_id: int
    category: str
    summary: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    )
    xml_excerpt: str = ""


EXTENDED_SECURITY_SUBSCRIPTIONS: tuple[tuple[str, int, str, str], ...] = (
    ("System", 7045, "persistence", "New Windows service installed (7045)"),
    ("Security", 4697, "persistence", "Service installed in Security log (4697)"),
    ("Security", 4698, "persistence", "Scheduled task created (4698)"),
    ("Security", 4720, "account", "Local user account created (4720)"),
    ("Security", 4732, "privilege", "Member added to security-enabled local group (4732)"),
    ("Microsoft-Windows-Windows Defender/Operational", 5001, "defense_evasion", "Windows Defender real-time protection disabled (5001)"),
)


class WindowsEventLogListener:
    """Subscribe to Security 1102 and System 104 without polling the log."""

    SUBSCRIPTIONS = (("Security", 1102), ("System", 104))

    def __init__(
        self,
        emit: Callable[[Any], bool],
        *,
        platform_name: Optional[str] = None,
        is_admin: Optional[Callable[[], bool]] = None,
        eventlog_api: Any = None,
        event_api: Any = None,
        extra_subscriptions: Sequence[tuple[str, int, str, str]] = (),
        emit_security_event: Optional[Callable[[SecurityEventRecord], bool]] = None,
    ):
        self._emit = emit
        self._emit_security = emit_security_event
        self._extra_subscriptions = tuple(extra_subscriptions)
        self._platform_name = platform_name or os.name
        self._is_admin = is_admin or _is_elevated
        self._eventlog = eventlog_api
        self._event = event_api
        self._stop = threading.Event()
        self._threads_lock = threading.Lock()
        self._threads: list[threading.Thread] = []
        self._warned = False
        self._warn_lock = threading.Lock()
        self._health = HealthTracker("eventlog_monitor")
        get_health_registry().register(self._health)

    @property
    def is_active(self) -> bool:
        """Thread-safe check whether at least one subscription thread is alive."""
        with self._threads_lock:
            return any(thread.is_alive() for thread in self._threads)

    @property
    def health(self) -> ComponentHealth:
        snap = self._health.snapshot()
        active = self.is_active
        snap.details["active_subscriptions"] = self._active_thread_count()
        if snap.running and not active and not snap.stopped:
            snap.state = "degraded"
            snap.running = False
            snap.details["dead_subscriptions"] = True
        return snap

    def _active_thread_count(self) -> int:
        with self._threads_lock:
            return sum(1 for thread in self._threads if thread.is_alive())

    def _warn_once(self, message: str, *args: Any) -> None:
        with self._warn_lock:
            if not self._warned:
                LOGGER.warning(message, *args)
                self._warned = True

    def start(self) -> bool:
        """Start subscriptions, or degrade once when unavailable."""
        with self._threads_lock:
            self._threads = [thread for thread in self._threads if thread.is_alive()]
            if self._threads:
                return True
        if self._platform_name != "nt":
            self._warn_once("Windows Event Log monitoring is available on Windows only")
            self._health.record_degraded(
                "Windows Event Log monitoring is available on Windows only",
                recoverable=False,
            )
            return False
        try:
            elevated = bool(self._is_admin())
        except (OSError, AttributeError, ValueError, RuntimeError) as exc:
            LOGGER.debug("Elevation check failed: %s", exc)
            elevated = False
        if not elevated:
            self._warn_once("Windows Event Log monitoring needs administrator rights; continuing without it")
            self._health.record_degraded(
                "Administrator rights required for Security/System Event Log subscriptions",
                recoverable=False,
            )
            return False

        try:
            if self._eventlog is None:
                import win32evtlog
                self._eventlog = win32evtlog
            if self._event is None:
                import win32event
                self._event = win32event
        except ImportError as exc:
            self._warn_once("pywin32 Event Log APIs unavailable: %s", exc)
            self._health.record_degraded(f"pywin32 unavailable: {exc}", recoverable=False)
            return False

        self._stop.clear()
        self._health.mark_starting(subscriptions=len(self.SUBSCRIPTIONS) + len(self._extra_subscriptions))
        new_threads: list[threading.Thread] = []
        for channel, event_id in self.SUBSCRIPTIONS:
            thread = threading.Thread(
                target=self._subscription_loop,
                args=(channel, event_id),
                name=f"aurora-eventlog-{channel.lower()}-{event_id}",
                daemon=True,
            )
            new_threads.append(thread)
        for channel, event_id, category, summary in self._extra_subscriptions:
            thread = threading.Thread(
                target=self._security_subscription_loop,
                args=(channel, event_id, category, summary),
                name=f"aurora-eventlog-sec-{event_id}",
                daemon=True,
            )
            new_threads.append(thread)
        with self._threads_lock:
            self._threads.extend(new_threads)
        for thread in new_threads:
            thread.start()
        self._health.record_success(active_subscriptions=len(new_threads))
        return True

    def _run_subscription(
        self,
        *,
        channel: str,
        event_id: int,
        query: str,
        on_match: Callable[[str], Any],
        warn_on_error: bool,
    ) -> None:
        eventlog = self._eventlog
        event_api = self._event
        signal = None
        subscription = None
        try:
            signal = event_api.CreateEvent(None, 0, 0, None)
            subscription = eventlog.EvtSubscribe(
                channel,
                eventlog.EvtSubscribeToFutureEvents,
                SignalEvent=signal,
                Query=query,
            )
            while not self._stop.is_set():
                if event_api.WaitForSingleObject(signal, 1000) != event_api.WAIT_OBJECT_0:
                    continue
                events = eventlog.EvtNext(subscription, 32, Timeout=0)
                event = None
                for event in events:
                    xml = eventlog.EvtRender(event, eventlog.EvtRenderEventXml)
                    if isinstance(xml, bytes):
                        xml = xml.decode("utf-8", errors="replace")
                    match = re.search(r"<EventID(?:\s+[^>]*)?>(\d+)</EventID>", xml)
                    if match and int(match.group(1)) == event_id:
                        on_match(xml)
                        self._health.record_success(last_channel=channel, last_event_id=event_id)
                del event
                del events
        except Exception as exc:
            # pywin32 raises pywintypes.error (and mocks raise Exception); isolate per channel.
            if warn_on_error:
                self._warn_once("Could not subscribe to the %s event log: %s", channel, exc)
                self._health.record_error(exc, recoverable=True, channel=channel, event_id=event_id)
            else:
                LOGGER.debug("Optional Event Log subscription %s/%d unavailable: %s", channel, event_id, exc)
        finally:
            # pywin32 EVT handles close when their wrapper objects are released.
            subscription = None
            signal = None

    def _subscription_loop(self, channel: str, event_id: int) -> None:
        query = (
            f"*[System[Provider[@Name='Microsoft-Windows-Eventlog'] "
            f"and EventID={event_id}]]"
        )
        self._run_subscription(
            channel=channel,
            event_id=event_id,
            query=query,
            on_match=lambda _xml: self._emit(LogClearEvent(channel=channel, event_id=event_id)),
            warn_on_error=True,
        )

    def _security_subscription_loop(
        self, channel: str, event_id: int, category: str, summary: str
    ) -> None:
        def _emit_record(xml: str) -> None:
            record = SecurityEventRecord(
                channel=channel,
                event_id=event_id,
                category=category,
                summary=summary,
                xml_excerpt=xml[:512],
            )
            if self._emit_security is not None:
                self._emit_security(record)
            else:
                self._emit(record)

        self._run_subscription(
            channel=channel,
            event_id=event_id,
            query=f"*[System[EventID={event_id}]]",
            on_match=_emit_record,
            warn_on_error=False,
        )

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        end_time = time.monotonic() + timeout
        with self._threads_lock:
            threads = list(self._threads)
        for thread in threads:
            thread.join(timeout=max(0.0, end_time - time.monotonic()))
        with self._threads_lock:
            self._threads = [thread for thread in self._threads if thread.is_alive()]
        self._health.mark_stopped()


def _is_elevated() -> bool:
    if os.name != "nt":
        return False
    return bool(ctypes.windll.shell32.IsUserAnAdmin())
