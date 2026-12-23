"""Command-line entry point for Aurora telemetry and file monitoring."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import logging.handlers
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, TextIO

import psutil
from rich.console import Console
from rich.table import Table

from config import (
    AUDIT_LOG_PATH,
    AURORA_RSS_BUDGET_MB,
    DB_PATH,
    LLM_DIR,
    MACHINE_ID,
    MODELS_DIR,
    VALID_WORKLOAD_TAGS,
)
from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.collector_v2 import (
    get_collector_health,
    get_gpu_vram_free_mb,
    get_sensor_health,
    run_collector,
    set_workload_tag,
)
from Data.file_monitor import FileMonitor
from Data.storage import MetricsDB, get_db
from aurora.assistant.installer import DEFAULT_MODEL_NAME, DEFAULT_MODEL_URL, LLMInstaller, LLMIntegrityError
from aurora.assistant.policy import AssistantPolicy
from aurora.assistant.service import AssistantService
from aurora.engine import DefenseEngine
from aurora.health import get_health_registry
from aurora.incidents import IncidentManager
from aurora.gui.desktop import open_desktop_window
from aurora.gui.tray import WindowsTrayIcon
from aurora.ipc import AuroraIPCClient, AuroraIPCServer
from aurora.ml.registry import ArtifactIntegrityError, ModelRegistry
from aurora.ml.training import (
    load_rows_from_csv,
    load_snapshots_from_db,
    train_anomaly_model,
    train_workload_model,
)
from aurora.response.audit import AuditLog
from aurora.response.engine import ResponseEngine
from aurora.response.policy import OperatingMode


LOGGER = logging.getLogger("aurora")


class _LoggingStream(io.StringIO):
    """Turn redirected collector writes into records on the configured logger (re-entrancy safe)."""

    def __init__(self, level: int):
        super().__init__()
        self.level = level
        self.pending = ""
        self._busy = threading.local()

    def write(self, s: str) -> int:
        if getattr(self._busy, "active", False):
            # Never recurse if logging.Handler.handleError writes to sys.stderr.
            raw_err = getattr(sys, "__stderr__", None)
            if raw_err is not None and raw_err is not self:
                try:
                    raw_err.write(s)
                except OSError:
                    pass
            return len(s)
        self._busy.active = True
        try:
            self.pending += s
            while "\n" in self.pending:
                line, self.pending = self.pending.split("\n", 1)
                if line.strip():
                    LOGGER.log(self.level, "%s", line)
            return len(s)
        finally:
            self._busy.active = False

    def flush(self) -> None:
        if getattr(self._busy, "active", False):
            return
        self._busy.active = True
        try:
            if self.pending.strip():
                LOGGER.log(self.level, "%s", self.pending)
            self.pending = ""
        finally:
            self._busy.active = False


class _SafeRotatingFileHandler(logging.handlers.RotatingFileHandler):
    """Windows-safe RotatingFileHandler that tolerates transient rollover locks without recursing."""

    def _reset_stream(self) -> None:
        stream = getattr(self, "stream", None)
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass
        self.stream = None  # type: ignore[assignment]

    def doRollover(self) -> None:
        try:
            super().doRollover()
        except (PermissionError, OSError):
            # Another Aurora process or AV scanner briefly held aurora.log on Windows;
            # reopen in append mode and skip this rotation cycle cleanly.
            if self.stream is None or self.stream.closed:
                try:
                    self.stream = self._open()
                except OSError:
                    self._reset_stream()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if self.shouldRollover(record):
                self.doRollover()
            logging.FileHandler.emit(self, record)
        except (PermissionError, OSError):
            # Reopen stream on next write; never feed handleError back into redirected stderr.
            self._reset_stream()
        except Exception:
            self.handleError(record)

    def handleError(self, record: logging.LogRecord) -> None:
        _, exc, _ = sys.exc_info()
        if isinstance(exc, (PermissionError, OSError)):
            self._reset_stream()
            return
        super().handleError(record)


def _print_alert(alert: Alert, *, stream: Optional[TextIO] = None) -> None:
    print(f"{alert.severity} {alert.timestamp} {alert.title}", file=stream, flush=True)


def _run_collector(
    stop_event: threading.Event,
    quiet: bool,
    failure_event: threading.Event,
    on_snapshot: Optional[Callable[[SystemSnapshotV2], None]] = None,
) -> None:
    collector_kwargs: dict[str, Any] = {"verbose": not quiet, "stop_event": stop_event}
    if on_snapshot is not None:
        collector_kwargs["on_snapshot"] = on_snapshot
    try:
        if quiet:
            stdout = _LoggingStream(logging.INFO)
            stderr = _LoggingStream(logging.WARNING)
            with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
                run_collector(**collector_kwargs)
            stdout.flush()
            stderr.flush()
        else:
            run_collector(**collector_kwargs)
    except Exception:
        LOGGER.exception("Collector stopped after an error")
        failure_event.set()
        stop_event.set()
    finally:
        # Close only this thread's own SQLite connection (never another thread's).
        try:
            storage = get_db()
            storage.flush()
            storage.close()
        except Exception:
            LOGGER.exception("Could not flush collector storage")
            failure_event.set()
            stop_event.set()


def _start_monitor(monitor: FileMonitor, stop_event: threading.Event) -> None:
    try:
        if not stop_event.is_set():
            monitor.start()
    except Exception as exc:
        LOGGER.warning("Module B could not start; telemetry collection will continue: %s", exc)
    finally:
        storage = getattr(monitor, "storage", None)
        if storage is not None:
            try:
                storage.flush()
                storage.close()
            except Exception:
                LOGGER.exception("Could not flush Module B startup storage")


def run(
    tag: str | None = None,
    quiet: bool = False,
    *,
    plain: bool = False,
    tui: bool = False,
    tray: bool = True,
    open_gui: bool = True,
    tab: str = "overview",
    mode: OperatingMode = "OBSERVE",
) -> int:
    """Run telemetry, Module B, and the autonomous DefenseEngine until interrupted.

    Defaults to the lightweight engine + local IPC + Native Desktop GUI + Win32 tray.
    Pass ``tui=True`` for the legacy Textual terminal dashboard or ``plain=True`` for
    a headless console alert stream.
    """
    storage = get_db()
    if tag and not set_workload_tag(tag):
        LOGGER.error("Unsupported workload tag: %s", tag)
        return 2

    if plain:
        return _run_plain(storage, quiet=quiet, mode=mode)
    if tui:
        return _run_dashboard(storage, mode=mode)

    return _run_engine(storage, mode=mode, tray=tray, open_gui=open_gui, tab=tab)


def _create_defense_engine(storage: Any, *, mode: OperatingMode) -> Optional[DefenseEngine]:
    """Create DefenseEngine only when backed by a real MetricsDB (safe for mocked CLI tests)."""
    return DefenseEngine(storage, mode=mode) if isinstance(storage, MetricsDB) else None


@contextlib.contextmanager
def _runtime_session(
    storage: Any,
    *,
    quiet: bool,
    mode: OperatingMode,
    extra_snapshot_hook: Optional[Callable[[SystemSnapshotV2], None]] = None,
) -> Iterator[tuple[threading.Event, threading.Event, FileMonitor, Optional[DefenseEngine]]]:
    """Start collector, Module B, and DefenseEngine threads with deterministic teardown."""
    stop_event = threading.Event()
    collector_failed = threading.Event()
    defense_engine = _create_defense_engine(storage, mode=mode)
    monitor_kwargs: dict[str, Any] = {"storage": storage}
    if defense_engine is not None:
        monitor_kwargs["on_alert"] = defense_engine.submit_alert
        monitor_kwargs["enable_extended_event_logs"] = True
    monitor = FileMonitor(**monitor_kwargs)

    def _dispatch_snapshot(snap: SystemSnapshotV2) -> None:
        if defense_engine is not None:
            defense_engine.submit_snapshot(snap)
        if extra_snapshot_hook is not None:
            extra_snapshot_hook(snap)

    collector_args: tuple[Any, ...] = (
        (stop_event, quiet, collector_failed, _dispatch_snapshot)
        if (defense_engine is not None or extra_snapshot_hook is not None)
        else (stop_event, quiet, collector_failed)
    )
    collector_thread = threading.Thread(
        target=_run_collector, args=collector_args, name="aurora-collector", daemon=True
    )
    monitor_thread = threading.Thread(
        target=_start_monitor, args=(monitor, stop_event), name="aurora-monitor-bootstrap", daemon=True
    )
    if defense_engine is not None:
        defense_engine.start()
    collector_thread.start()
    monitor_thread.start()
    try:
        yield stop_event, collector_failed, monitor, defense_engine
    finally:
        stop_event.set()
        try:
            monitor.stop()
        except Exception as exc:
            LOGGER.warning("Error while stopping Module B: %s", exc)
        if defense_engine is not None:
            defense_engine.stop(timeout=3.0)
        monitor_thread.join(timeout=3.0)
        collector_thread.join(timeout=3.0)
        storage.flush()
        storage.close()


def _run_plain(storage: MetricsDB, quiet: bool = False, *, mode: OperatingMode = "OBSERVE") -> int:
    """Headless mode: print one alert per line to the console."""
    console = sys.stdout
    seen_ids = {alert.id for alert in storage.get_alerts(limit=500)}
    with _runtime_session(storage, quiet=quiet, mode=mode) as (stop_event, collector_failed, _, _):
        try:
            while not collector_failed.is_set():
                for alert in reversed(storage.get_alerts(limit=500)):
                    if alert.id not in seen_ids:
                        _print_alert(alert, stream=console)
                        seen_ids.add(alert.id)
                stop_event.wait(0.5)
        except KeyboardInterrupt:
            pass
    return 1 if collector_failed.is_set() else 0


# ── Logging configuration ───────────────────────────────────────────────

class _LogCaptureHandler(logging.Handler):
    """Captures recent log records so WARNING+ lines can be shown in the UI."""

    def __init__(self, capacity: int = 80):
        super().__init__(level=logging.WARNING)
        self.records: deque[logging.LogRecord] = deque(maxlen=capacity)

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


_LOG_CAPTURE: Optional[_LogCaptureHandler] = None


def _setup_dashboard_logging() -> None:
    """Route logging to a rotating file in the data dir (never the console)."""
    global _LOG_CAPTURE
    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.INFO)

    log_path = os.path.join(os.path.dirname(DB_PATH), "aurora.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    file_handler = _SafeRotatingFileHandler(
        log_path, maxBytes=1_000_000, backupCount=3, encoding="utf-8", delay=True
    )
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root.addHandler(file_handler)

    capture = _LogCaptureHandler()
    root.addHandler(capture)
    _LOG_CAPTURE = capture
    logging.getLogger("aurora").setLevel(logging.INFO)


def _configure_logging(*, dashboard: bool) -> None:
    if dashboard:
        _setup_dashboard_logging()
    else:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")


def _recent_warnings() -> list[str]:
    """Return the most recent captured WARNING+ log lines (full readable text, deduplicated)."""
    if _LOG_CAPTURE is None:
        return []
    seen: list[str] = []
    for record in list(_LOG_CAPTURE.records)[-12:]:
        msg = record.getMessage().strip()
        if msg and msg not in seen:
            seen.append(msg)
    return seen[-6:]


# ── Dashboard & Headless Engine / Tray ──────────────────────────────────

def _run_dashboard(storage: Any, *, mode: OperatingMode = "OBSERVE") -> int:
    """Run the legacy Textual TUI (lazy-imported only when explicitly requested)."""
    from aurora_ui import AuroraApp

    with _runtime_session(storage, quiet=True, mode=mode) as (_, collector_failed, monitor, defense_engine):
        try:
            AuroraApp(
                storage,
                machine_id=MACHINE_ID,
                monitor=monitor,
                defense_engine=defense_engine,
                warning_provider=_recent_warnings,
                collector_failed=collector_failed,
            ).run()
        except KeyboardInterrupt:
            pass
    return 1 if collector_failed.is_set() else 0


def _run_engine(
    storage: MetricsDB,
    *,
    mode: OperatingMode = "OBSERVE",
    tray: bool = True,
    open_gui: bool = False,
    tab: str = "overview",
) -> int:
    """Run the always-on headless defense engine with loopback IPC + optional Win32 tray."""
    from Data.eventlog_monitor import _is_elevated

    existing = AuroraIPCClient.discover()
    if existing is not None:
        # If the user explicitly relaunched Aurora as Administrator while a non-admin engine
        # was already running, gracefully replace the non-admin engine so Event Log & elevated
        # sensors actually activate.
        if _is_elevated() and not existing.info.elevated:
            LOGGER.info(
                "Replacing non-elevated Aurora engine (PID %d) with elevated Administrator instance",
                existing.info.pid,
            )
            try:
                existing.post("/api/shutdown", timeout=2.0)
            except Exception:
                pass
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and psutil.pid_exists(existing.info.pid):
                time.sleep(0.15)
        else:
            if open_gui:
                open_desktop_window(existing.info.gui_url(tab=tab), blocking=False)
                print(f"Connected to running Aurora engine (PID {existing.info.pid}) on {existing.info.base_url}")
            else:
                print(f"Aurora engine is already running (PID {existing.info.pid}) on {existing.info.base_url}")
            return 0

    shutdown_event = threading.Event()
    ipc_holder: dict[str, Optional[AuroraIPCServer]] = {"server": None}

    def _on_snap(snap: SystemSnapshotV2) -> None:
        srv = ipc_holder.get("server")
        if srv is not None:
            srv.on_snapshot(snap)

    with _runtime_session(storage, quiet=True, mode=mode, extra_snapshot_hook=_on_snap) as (
        stop_event,
        collector_failed,
        monitor,
        defense_engine,
    ):
        def _request_shutdown() -> None:
            shutdown_event.set()
            stop_event.set()

        ipc = AuroraIPCServer(
            storage,
            defense_engine=defense_engine,
            monitor=monitor,
            machine_id=MACHINE_ID,
            warning_provider=_recent_warnings,
            on_shutdown=_request_shutdown,
        )
        ipc_holder["server"] = ipc
        info = ipc.start()

        def _tray_status() -> tuple[str, str]:
            if defense_engine is None:
                return "normal", "Aurora Defender — Running"
            st = defense_engine.state_snapshot()
            open_incs = len(defense_engine.incidents.get_incidents(limit=20, include_closed=False))
            if st.emergency_disabled or open_incs > 0:
                return "critical", f"Aurora [{st.mode}] — {open_incs} incident(s)"
            if _recent_warnings():
                return "warning", f"Aurora [{st.mode}] — {st.workload}"
            return "normal", f"Aurora [{st.mode}] — {st.workload} (normal)"

        tray_icon: Optional[WindowsTrayIcon] = None
        if tray:
            tray_icon = WindowsTrayIcon(
                on_open_dashboard=lambda: open_desktop_window(info.gui_url(tab="overview"), blocking=False),
                on_open_chat=lambda: open_desktop_window(info.gui_url(tab="assistant"), blocking=False),
                on_set_mode=lambda m: defense_engine.response.set_mode(m, actor="tray") if defense_engine else None,
                on_panic=lambda: defense_engine.response.emergency_disable(actor="tray") if defense_engine else None,
                on_quit=_request_shutdown,
                status_provider=_tray_status,
            )
            tray_icon.start()

        if open_gui:
            open_desktop_window(info.gui_url(tab=tab), blocking=False)

        try:
            while not shutdown_event.is_set() and not collector_failed.is_set():
                shutdown_event.wait(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            if tray_icon is not None:
                tray_icon.stop()
            ipc.stop()
    return 1 if collector_failed.is_set() else 0


def cmd_stop() -> int:
    """Stop a running background Aurora engine over authenticated loopback IPC."""
    client = AuroraIPCClient.discover()
    if client is None:
        print("No running Aurora engine detected.")
        return 0
    try:
        client.post("/api/shutdown")
        print(f"Shutdown signal sent to Aurora engine (PID {client.info.pid}).")
        return 0
    except Exception as exc:
        print(f"Could not stop Aurora engine: {exc}", file=sys.stderr)
        return 1


def _cli_console() -> Optional[Console]:
    """Return a Rich Console only on interactive terminals (keeps pipes/tests clean plain text)."""
    return Console() if sys.stdout.isatty() else None


def show_alerts(limit: int) -> int:
    """Print recent stored alerts, newest first."""
    alerts = get_db().get_alerts(limit=limit)
    console = _cli_console()
    if console is None:
        for alert in alerts:
            _print_alert(alert)
        return 0
    if not alerts:
        console.print("[dim]No alerts recorded.[/dim]")
        return 0
    table = Table(title=f"Recent Alerts (showing {len(alerts)})", show_lines=False)
    table.add_column("Severity", width=10)
    table.add_column("Timestamp", style="dim", width=22)
    table.add_column("Module", style="cyan", width=15)
    table.add_column("Count", justify="right", width=5)
    table.add_column("Title")
    colors = {"critical": "bold red", "warning": "yellow", "info": "cyan"}
    for alert in alerts:
        sev = alert.severity.lower()
        table.add_row(
            f"[{colors.get(sev, 'white')}]{sev.upper()}[/]",
            alert.timestamp[:19].replace("T", " "),
            alert.module,
            str(alert.grouped_count),
            alert.title,
        )
    console.print(table)
    return 0


# Number of recent snapshots used to average the rolling bandwidth metrics.
BANDWIDTH_AVERAGE_WINDOW = 60


def _round_optional(value: Optional[float], ndigits: int = 2) -> Optional[float]:
    """Round a nullable float, leaving ``None`` untouched."""
    if value is None:
        return None
    return round(float(value), ndigits)


def _top_gpu_memory_process(snap: SystemSnapshotV2) -> dict[str, Any] | None:
    """Aggregate the top GPU-memory process: pid, cpu %, and GPU memory MB."""
    best = None
    for proc in snap.top_gpu_processes:
        if proc.gpu_memory_mb is None:
            continue
        if best is None or proc.gpu_memory_mb > best.gpu_memory_mb:
            best = proc
    if best is None:
        return None
    return {
        "pid": best.pid,
        "name": best.name,
        "cpu-percent": _round_optional(best.cpu_percent, 2),
        "gpu-memory-mb": _round_optional(best.gpu_memory_mb, 2),
    }


def _bandwidth_averages(
    storage: MetricsDB, machine_id: str
) -> tuple[Optional[float], Optional[float], int]:
    """Average bw_rolling_mean and bw_spike over recent snapshots."""
    recent = storage.query(machine_id=machine_id, limit=BANDWIDTH_AVERAGE_WINDOW)
    means = [s.bw_rolling_mean for s in recent if s.bw_rolling_mean is not None]
    spikes = [s.bw_spike for s in recent if s.bw_spike is not None]
    avg_mean = sum(means) / len(means) if means else None
    avg_spike = sum(spikes) / len(spikes) if spikes else None
    return (
        _round_optional(avg_mean, 2),
        _round_optional(avg_spike, 2),
        len(recent),
    )


def _display_value(value: Optional[float], suffix: str = "", digits: int = 1) -> str:
    """Format a numeric reading or show N/A when that sensor is unavailable."""
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def _database_counts(storage: Optional[MetricsDB] = None) -> dict[str, int]:
    """Return total telemetry samples, alerts, and file observations."""
    db = storage or get_db()
    return {
        "snapshots": db.count_snapshots(),
        "alerts": db.count_alerts(),
        "file_observations": db.count_file_observations(),
    }


def _print_defense_and_db_summary(
    storage: MetricsDB, counts: dict[str, int], latest: Optional[SystemSnapshotV2] = None
) -> None:
    """Print database counts, model registry, protection mode, and sensor health."""
    inc_mgr = IncidentManager(storage)
    resp = ResponseEngine(storage=storage, incidents=inc_mgr)
    models = ModelRegistry(MODELS_DIR).list_models()
    active_models = [
        f"{name}@{info['active_version']}({'ok' if info['verified'] else 'FAIL'})"
        for name, info in sorted(models.items())
        if info.get("active_version")
    ]
    sensors = get_sensor_health()
    col_health = get_collector_health()
    col_state = col_health.state if col_health.running else ("idle-cli" if latest else "not-running")
    nvml_state = (
        sensors["nvml"].state
        if sensors["nvml"].state != "starting"
        else ("available" if (latest and latest.gpu_util_pct is not None) else "unknown")
    )
    lhm_state = (
        sensors["lhm"].state
        if sensors["lhm"].state != "starting"
        else ("available" if (latest and latest.cpu_package_temp_c is not None) else "unavailable")
    )

    print("\nDefense & Models")
    mode_label = f"PANIC/{resp.mode}" if resp.emergency_disabled else resp.mode
    print(f"  Protection mode:    {mode_label}")
    print(f"  Active ML models:   {', '.join(active_models) if active_models else 'none (baseline-only)'}")
    llm_st = LLMInstaller(LLM_DIR).status()
    llm_label = f"{llm_st.model_name} (verified)" if llm_st.verified else "not installed (grounded fallback)"
    print(f"  Local GPU LLM:      {llm_label}")
    print(f"  Host RAM budget:    < {AURORA_RSS_BUDGET_MB:.0f} MB (Aurora.exe; GPU worker tracked separately)")
    print(f"  Sensors:            collector={col_state}, nvml={nvml_state}, lhm={lhm_state}")

    print("\nDatabase")
    print(f"  Snapshots:          {counts['snapshots']}")
    print(f"  Alerts recorded:    {counts['alerts']}")
    print(f"  Incidents recorded: {inc_mgr.count_incidents()}")
    print(f"  Response actions:   {len(resp.list_actions(limit=1000))}")
    print(f"  File observations:  {counts['file_observations']}")


def show_status() -> int:
    """Print the latest snapshot, defense posture, and SQLite counts."""
    storage = get_db()
    latest = storage.get_latest(MACHINE_ID)
    counts = _database_counts(storage)

    print("Aurora status")
    print("=============")
    if latest is None:
        print("No telemetry samples found.")
        _print_defense_and_db_summary(storage, counts, None)
        return 0

    bw_rolling_avg, bw_spike_avg, bw_samples = _bandwidth_averages(storage, MACHINE_ID)
    cores = ", ".join(f"{core:.1f}%" for core in latest.cpu_per_core_pct) or "N/A"
    top_process = _top_gpu_memory_process(latest)
    if top_process:
        top_process_text = (
            f"{top_process['name']} (PID {top_process['pid']}; "
            f"{_display_value(top_process['gpu-memory-mb'], ' MB')} GPU memory, "
            f"{_display_value(top_process['cpu-percent'], '%')} CPU)"
        )
    else:
        top_process_text = "N/A"

    print(f"Sample: {latest.timestamp}  |  Machine: {latest.machine_id}  |  Workload: {latest.workload_tag}")
    print("\nCPU")
    print(f"  Usage:              {_display_value(latest.cpu_pct, '%')}")
    print(f"  Per core:           {cores}")
    print(f"  Change:             {_display_value(latest.cpu_delta, '%', 2)}")
    print(
        f"  Rolling average:    {_display_value(latest.cpu_rolling_mean, '%', 2)} "
        f"(std {_display_value(latest.cpu_rolling_std, '%', 2)})"
    )

    print("\nMemory")
    print(f"  Usage:              {_display_value(latest.ram_pct, '%')}")
    print(
        f"  Used / total:       {_display_value(latest.ram_used_mb, ' MB', 2)} / "
        f"{_display_value(latest.ram_total_mb, ' MB', 2)}"
    )
    print(f"  Available:          {_display_value(latest.ram_available_mb, ' MB', 2)}")
    print(f"  Change:             {_display_value(latest.ram_delta, '%', 2)}")
    print(
        f"  Rolling average:    {_display_value(latest.ram_rolling_mean, '%', 2)} "
        f"(std {_display_value(latest.ram_rolling_std, '%', 2)})"
    )

    print("\nDisk")
    print(f"  Usage:              {_display_value(latest.disk_pct, '%')}")
    print(
        f"  Free / total:       {_display_value(latest.disk_free_gb, ' GB', 2)} / "
        f"{_display_value(latest.disk_total_gb, ' GB', 2)}"
    )

    print("\nNetwork")
    print(f"  Bandwidth:          {_display_value(latest.bandwidth_kbps, ' kbps', 2)}")
    print(f"  Packet rate:        {_display_value(latest.packet_rate_pps, ' packets/s', 2)}")
    print(
        f"  Rolling bandwidth: {_display_value(bw_rolling_avg, ' kbps', 2)} "
        f"(average over {bw_samples} samples)"
    )
    print(f"  Average spike:      {_display_value(bw_spike_avg, 'x', 2)}")

    print("\nGPU")
    print(f"  Usage:              {_display_value(latest.gpu_util_pct, '%')}")
    print(
        f"  Memory:             {_display_value(latest.gpu_mem_used_mb, ' MB', 2)} / "
        f"{_display_value(latest.gpu_mem_total_mb, ' MB', 2)}"
    )
    print(f"  Memory usage:       {_display_value(latest.gpu_mem_pct, '%')}")
    print(f"  Temperature:        {_display_value(latest.gpu_temp_c, ' deg C')}")
    print(f"  Fan:                {_display_value(latest.gpu_fan_pct, '%')}")
    print(
        f"  Core / memory clock: {_display_value(latest.gpu_core_clock_mhz, ' MHz', 0)} / "
        f"{_display_value(latest.gpu_mem_clock_mhz, ' MHz', 0)}"
    )
    print(f"  Power limit:        {_display_value(latest.gpu_power_limit_w, ' W')}")
    print(f"  Top memory process: {top_process_text}")

    print("\nCollector")
    print(f"  CPU:                {_display_value(latest.collector_cpu_pct, '%', 2)}")
    print(f"  Memory:             {_display_value(latest.collector_rss_mb, ' MB', 2)}")

    _print_defense_and_db_summary(storage, counts, latest)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    """Train and verify local anomaly and/or workload ML models without data leakage."""
    registry = ModelRegistry(args.models_dir or MODELS_DIR)
    if args.csv:
        X, labels = load_rows_from_csv(args.csv, limit=args.limit)
    else:
        storage = get_db()
        X, labels = load_snapshots_from_db(storage, limit=args.limit or 50_000)

    if X.shape[0] < 30:
        print(
            f"Not enough telemetry samples to train safely (found {X.shape[0]}, need >= 30). "
            "Run Aurora first to collect baseline telemetry or pass --csv.",
            file=sys.stderr,
        )
        return 2

    reports: list[dict[str, Any]] = []
    if args.model_type in {"anomaly", "all"}:
        if args.workload and args.workload != "global":
            mask = [lbl == args.workload for lbl in labels]
            subset = X[mask]
            if subset.shape[0] < 30:
                print(f"Need >= 30 rows for workload '{args.workload}', found {subset.shape[0]}", file=sys.stderr)
                return 2
            rep = train_anomaly_model(
                subset,
                registry=registry,
                model_name=f"anomaly_{args.workload}",
                workload=args.workload,
                seed=args.seed,
            )
        else:
            rep = train_anomaly_model(X, registry=registry, model_name="anomaly_global", workload="global", seed=args.seed)
        reports.append({"model": rep.model_name, "version": rep.version, "metrics": rep.metrics})

    if args.model_type in {"workload", "all"}:
        try:
            rep = train_workload_model(X, labels, registry=registry, seed=args.seed)
            reports.append({"model": rep.model_name, "version": rep.version, "metrics": rep.metrics})
        except ValueError as exc:
            if args.model_type == "workload":
                print(f"Workload training skipped: {exc}", file=sys.stderr)
                return 2
            LOGGER.info("Workload classifier skipped: %s", exc)

    print(json.dumps({"trained": reports}, indent=2))
    return 0


def cmd_models(args: argparse.Namespace) -> int:
    registry = ModelRegistry(args.models_dir or MODELS_DIR)
    if args.action == "list":
        models = registry.list_models()
        console = _cli_console()
        if console is None or getattr(args, "as_json", False):
            print(json.dumps(models, indent=2))
            return 0
        if not models:
            console.print("[dim]No trained local models in registry. Run: python -m aurora train[/dim]")
            return 0
        table = Table(title="Local Model Registry")
        table.add_column("Model", style="bold cyan")
        table.add_column("Active Version")
        table.add_column("SHA-256", justify="center")
        table.add_column("Versions", justify="right")
        table.add_column("Key Metrics")
        for name, info in sorted(models.items()):
            ver = info.get("active_version") or "—"
            badge = "[bold green]OK[/]" if info.get("verified") else "[bold red]FAIL[/]"
            metrics = info.get("metrics") or {}
            summary = ", ".join(
                f"{k}={v}" for k, v in metrics.items()
                if k in {"threshold", "test_benign_fpr", "test_accuracy", "test_macro_f1", "classes"}
            )
            table.add_row(name, ver, badge, str(len(info.get("versions", []))), summary or "—")
        console.print(table)
        return 0
    if args.action == "verify":
        models = registry.list_models()
        ok = True
        for name, info in models.items():
            ver = info.get("active_version")
            if not ver:
                continue
            try:
                registry.verify_version(name, ver)
                print(f"OK   {name}@{ver}")
            except ArtifactIntegrityError as exc:
                print(f"FAIL {name}@{ver}: {exc}", file=sys.stderr)
                ok = False
        return 0 if ok else 1
    if args.action == "rollback":
        if not args.name:
            print("Specify a model name to roll back.", file=sys.stderr)
            return 2
        try:
            manifest = registry.rollback(args.name)
            print(f"Rolled back {args.name} to verified version {manifest.version}")
            return 0
        except (FileNotFoundError, ValueError, ArtifactIntegrityError) as exc:
            print(f"Rollback failed: {exc}", file=sys.stderr)
            return 2
    return 2


def cmd_incidents(args: argparse.Namespace) -> int:
    mgr = IncidentManager(get_db())
    if args.inspect:
        inc = next(
            (i for i in mgr.get_incidents(limit=200) if i.id == args.inspect or i.id.startswith(args.inspect)),
            None,
        )
        if inc is None:
            print(f"Incident not found: {args.inspect}", file=sys.stderr)
            return 1
        print(json.dumps(inc.to_dict(), indent=2))
        return 0
    incs = mgr.get_incidents(limit=args.limit)
    console = _cli_console()
    if console is None or getattr(args, "as_json", False):
        if getattr(args, "as_json", False):
            print(json.dumps([i.to_dict() for i in incs], indent=2))
            return 0
        for inc in incs:
            print(
                f"{inc.id[:8]}  {inc.severity.upper():8s}  conf={inc.confidence:.2f}  "
                f"status={inc.response_status:16s}  sources={','.join(inc.sources)}  {inc.title}"
            )
        return 0
    if not incs:
        console.print("[dim]No security incidents recorded.[/dim]")
        return 0
    table = Table(title=f"Correlated Security Incidents ({len(incs)})")
    table.add_column("ID", style="bold", width=10)
    table.add_column("Severity", width=10)
    table.add_column("Conf", justify="right", width=6)
    table.add_column("Status", width=16)
    table.add_column("Sources", style="cyan")
    table.add_column("Title")
    colors = {"critical": "bold red", "warning": "yellow", "info": "cyan"}
    for inc in incs:
        table.add_row(
            inc.id[:8],
            f"[{colors.get(inc.severity, 'white')}]{inc.severity.upper()}[/]",
            f"{inc.confidence:.2f}",
            inc.response_status,
            ",".join(inc.sources),
            inc.title,
        )
    console.print(table)
    return 0


def cmd_response(args: argparse.Namespace) -> int:
    # Fast-path via loopback IPC if a live Aurora engine is actively running.
    live_client = AuroraIPCClient.discover() if args.command in ("mode", "panic", "approve", "undo") else None
    if live_client is not None:
        try:
            if args.command == "mode":
                res = live_client.post("/api/mode", {"mode": args.value})
                print(f"Protection mode set to {res['mode']}")
                return 0
            if args.command == "panic":
                res = live_client.post("/api/panic", {"revert_active": bool(args.revert_active)})
                print(
                    f"Emergency autonomous disable active (OBSERVE forced; cancelled {res.get('cancelled', 0)} pending actions)."
                )
                return 0
            if args.command == "approve":
                res = live_client.post("/api/actions/approve", {"action_id": args.action_id})
                print(f"Action {res['action_id']} -> {res['status']}")
                return 0
            if args.command == "undo":
                res = live_client.post("/api/actions/undo", {"action_id": args.action_id})
                print(f"Action {res['action_id']} reverted")
                return 0
        except Exception as exc:
            print(f"{args.command.capitalize()} failed: {exc}", file=sys.stderr)
            return 2

    storage = get_db()
    mgr = IncidentManager(storage)
    resp = ResponseEngine(storage=storage, incidents=mgr)
    if args.command == "actions":
        for act in resp.list_actions(limit=args.limit):
            print(
                f"{act.action_id}  {act.status:10s}  {act.action_type:16s}  "
                f"mode={act.mode:7s}  inc={act.incident_id[:8]}  target={act.target}"
            )
        return 0
    if args.command == "mode":
        try:
            new_mode = resp.set_mode(args.value, actor="cli")
            print(f"Protection mode set to {new_mode}")
            return 0
        except (ValueError, RuntimeError) as exc:
            print(str(exc), file=sys.stderr)
            return 2
    if args.command == "panic":
        cancelled = resp.emergency_disable(actor="cli", revert_active=bool(args.revert_active))
        print(f"Emergency autonomous disable active (OBSERVE forced; cancelled {cancelled} pending actions).")
        return 0
    if args.command == "approve":
        try:
            rec = resp.approve_action(args.action_id, actor="cli")
            print(f"Action {rec.action_id} ({rec.action_type}) -> {rec.status}")
            return 0
        except (KeyError, ValueError, PermissionError) as exc:
            print(f"Approve failed: {exc}", file=sys.stderr)
            return 2
    if args.command == "undo":
        try:
            rec = resp.undo_action(args.action_id, actor="cli")
            print(f"Action {rec.action_id} ({rec.action_type}) reverted")
            return 0
        except (KeyError, ValueError, OSError, RuntimeError) as exc:
            print(f"Undo failed: {exc}", file=sys.stderr)
            return 2
    return 2


def cmd_audit(args: argparse.Namespace) -> int:
    log = AuditLog(args.path or AUDIT_LOG_PATH)
    if args.verify:
        ok, count, msg = log.verify_chain()
        print(f"Audit chain: {'VALID' if ok else 'TAMPERED'} ({count} entries; {msg})")
        return 0 if ok else 1
    for entry in log.read_recent(limit=args.limit):
        print(f"{entry['timestamp']}  {entry['event_type']:17s}  {entry['mode']:7s}  {entry['summary']}")
    return 0


def cmd_health() -> int:
    reg = get_health_registry()
    data = {k: v.to_dict() for k, v in reg.snapshot_all().items()}
    print(json.dumps({"overall": reg.overall_state(), "components": data}, indent=2))
    return 0


def cmd_llm(args: argparse.Namespace) -> int:
    installer = LLMInstaller(args.llm_dir or LLM_DIR)
    policy = AssistantPolicy.load()
    if args.action == "status":
        st = installer.status().to_dict()
        st["free_vram_mb"] = get_gpu_vram_free_mb()
        st["policy"] = policy.to_dict()
        print(json.dumps(st, indent=2))
        return 0
    if args.action == "verify":
        try:
            manifest = installer.verify()
            print(f"OK   {manifest['binary_file']} + {manifest['model_file']} (SHA-256 verified)")
            return 0
        except LLMIntegrityError as exc:
            print(f"FAIL {exc}", file=sys.stderr)
            return 1
    if args.action == "install":
        if not args.server:
            print("Provide --server <path-or-https-url-to-llama-server.exe-or-zip>", file=sys.stderr)
            return 2
        try:
            manifest = installer.install(
                server_source=args.server,
                model_source=args.model or DEFAULT_MODEL_URL,
                model_filename=args.model_name or DEFAULT_MODEL_NAME,
                expected_server_sha256=args.server_sha256,
                expected_model_sha256=args.model_sha256,
                progress=lambda msg: print(msg, flush=True),
            )
            print(json.dumps(manifest, indent=2))
            return 0
        except (OSError, ValueError, LLMIntegrityError) as exc:
            print(f"LLM install failed: {exc}", file=sys.stderr)
            return 2
    if args.action == "uninstall":
        removed = installer.uninstall()
        print("Removed local LLM runtime and model." if removed else "No local LLM installation found.")
        return 0
    return 2


def cmd_chat(args: argparse.Namespace) -> int:
    """Standalone Aurora Assistant console; loads GPU worker on open and unloads on exit."""
    storage = get_db()
    service = AssistantService(storage, machine_id=MACHINE_ID)
    decision = service.open_session()
    try:
        if args.ask:
            reply = service.ask(args.ask)
            print(f"[{reply.backend}] {reply.text}")
            for prop in reply.proposals:
                if prop.policy_status == "pending" and prop.action_id:
                    print(f"PROPOSAL [{prop.action_id}] {prop.action_type}: {prop.reason}")
            return 0

        wt = service.worker_telemetry()
        print("Aurora Assistant (Standalone)")
        print("=============================")
        if decision.allowed and wt.running:
            print(f"Engine: GPU ({wt.model_name}) | Worker PID {wt.pid} ({wt.host_rss_mb:.0f} MB host RAM)")
        else:
            print(f"Engine: Grounded zero-weight mode ({decision.reason})")
        print("Type a question, or /approve <id>, /reject <id>, /undo <id>, /unload, /exit")

        while True:
            try:
                line = input("\nyou > ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line.lower() in {"/exit", "/quit", "exit", "quit"}:
                break
            if line.lower() == "/unload":
                service.worker.unload(reason="operator_request")
                print("aurora > LLM worker unloaded (0 MB VRAM).")
                continue
            if line.lower().startswith("/approve "):
                aid = line.split(None, 1)[1].strip()
                try:
                    rec = service.approve(aid, actor="chat-cli")
                    print(f"aurora > Executed [{rec.action_id}] {rec.action_type} -> {rec.status} (undo: /undo {rec.action_id})")
                except (KeyError, ValueError, PermissionError) as exc:
                    print(f"aurora > Approve failed: {exc}")
                continue
            if line.lower().startswith("/reject "):
                aid = line.split(None, 1)[1].strip()
                try:
                    rec = service.reject(aid, actor="chat-cli")
                    print(f"aurora > Rejected [{rec.action_id}].")
                except KeyError as exc:
                    print(f"aurora > Reject failed: {exc}")
                continue
            if line.lower().startswith("/undo "):
                aid = line.split(None, 1)[1].strip()
                try:
                    rec = service.undo(aid, actor="chat-cli")
                    print(f"aurora > Reverted [{rec.action_id}] {rec.action_type}.")
                except (KeyError, ValueError, OSError, RuntimeError) as exc:
                    print(f"aurora > Undo failed: {exc}")
                continue

            reply = service.ask(line)
            print(f"aurora [{reply.backend}] > {reply.text}")
            for prop in reply.proposals:
                if prop.policy_status == "pending" and prop.action_id:
                    print(f"  PROPOSAL [{prop.action_id}] {prop.action_type}: {prop.reason}")
                    print(f"  Run '/approve {prop.action_id}' to execute or '/reject {prop.action_id}' to dismiss.")
                else:
                    print(f"  Proposal {prop.policy_status}: {prop.policy_reason}")
        return 0
    finally:
        service.close_session()
        storage.close()


def main(argv: list[str] | None = None) -> int:
    epilog = (
        "Examples:\n"
        "  aurora                                  Launch Aurora engine + tray + native Desktop GUI\n"
        "  aurora ui [--tab assistant]             Open Desktop GUI (reuses running tray engine)\n"
        "  aurora engine --tray --mode assist      Run headless background engine in system tray\n"
        "  aurora stop                             Gracefully stop the background Aurora engine\n"
        "  aurora run --tui                        Open legacy Textual terminal dashboard\n"
        "  aurora status                           Show latest metrics, ML models, and DB counts\n"
        "  aurora train --model-type all           Train local anomaly & workload models\n"
        "  aurora models list | verify | rollback  Manage SHA-256-verified local models\n"
        "  aurora incidents --inspect <id>         Show full incident explanation & evidence\n"
        "  aurora chat                             Open standalone on-demand GPU assistant console\n"
        "  aurora llm status | verify | install    Manage pinned SHA-256 GPU LLM runtime & GGUF\n"
        "  aurora approve <id> | undo <id>         Approve or revert a containment action\n"
        "  aurora panic                            Emergency disable autonomous actions\n"
        "  aurora audit --verify                   Verify SHA-256 response audit chain\n"
    )
    parser = argparse.ArgumentParser(
        prog="aurora",
        description="Aurora - local, workload-aware, ML-driven Windows endpoint defender",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command")

    run_parser = subparsers.add_parser("run", help="start Aurora engine + native Desktop GUI (default)")
    run_parser.add_argument("--tag", choices=sorted(VALID_WORKLOAD_TAGS), help="workload tag override")
    run_parser.add_argument("--quiet", action="store_true", help="suppress collector sample output")
    run_parser.add_argument(
        "--plain",
        action="store_true",
        help="headless mode: print one alert per line (no GUI)",
    )
    run_parser.add_argument(
        "--tui",
        action="store_true",
        help="launch legacy Textual terminal dashboard instead of Desktop GUI",
    )
    run_parser.add_argument("--no-tray", action="store_true", help="disable Windows system tray icon")
    run_parser.add_argument(
        "--mode",
        choices=["observe", "assist", "auto"],
        default="observe",
        help="autonomous response operating mode (default: observe)",
    )

    ui_parser = subparsers.add_parser("ui", help="open native Aurora Desktop GUI (connects to running engine)")
    ui_parser.add_argument(
        "--tab",
        choices=["overview", "incidents", "activity", "assistant", "system"],
        default="overview",
        help="initial GUI view",
    )
    ui_parser.add_argument("--mode", choices=["observe", "assist", "auto"], default="observe")

    eng_parser = subparsers.add_parser("engine", help="run always-on headless defense engine (+ optional tray)")
    eng_parser.add_argument("--mode", choices=["observe", "assist", "auto"], default="observe")
    eng_parser.add_argument("--tag", choices=sorted(VALID_WORKLOAD_TAGS), help="workload tag override")
    eng_parser.add_argument("--no-tray", action="store_true", help="run purely headless without system tray icon")

    subparsers.add_parser("stop", help="stop a running background Aurora engine cleanly")

    alerts_parser = subparsers.add_parser("alerts", help="print recent alerts from SQLite")
    alerts_parser.add_argument("--limit", type=int, default=20, help="number of recent alerts")
    subparsers.add_parser("status", help="print latest snapshot, defense mode, ML models, and DB counts")
    subparsers.add_parser("health", help="print component health registry snapshot")

    inc_parser = subparsers.add_parser("incidents", help="list or inspect correlated security incidents")
    inc_parser.add_argument("--limit", type=int, default=20)
    inc_parser.add_argument("--inspect", type=str, default=None, help="incident ID or prefix to inspect")
    inc_parser.add_argument("--json", dest="as_json", action="store_true", help="output raw JSON")

    train_parser = subparsers.add_parser("train", help="train local ML models using leakage-free chronological splits")
    train_parser.add_argument("--csv", type=Path, default=None, help="optional CSV dataset path (default: SQLite DB)")
    train_parser.add_argument("--model-type", choices=["anomaly", "workload", "all"], default="all")
    train_parser.add_argument("--workload", type=str, default="global", help="workload slice for anomaly model")
    train_parser.add_argument("--models-dir", type=Path, default=None)
    train_parser.add_argument("--limit", type=int, default=None)
    train_parser.add_argument("--seed", type=int, default=42)

    models_parser = subparsers.add_parser("models", help="list, verify, or roll back local model artifacts")
    models_parser.add_argument("action", choices=["list", "verify", "rollback"], nargs="?", default="list")
    models_parser.add_argument("name", nargs="?", default=None, help="model name for rollback")
    models_parser.add_argument("--models-dir", type=Path, default=None)
    models_parser.add_argument("--json", dest="as_json", action="store_true", help="output raw JSON")

    actions_parser = subparsers.add_parser("actions", help="list response actions")
    actions_parser.add_argument("--limit", type=int, default=20)
    mode_parser = subparsers.add_parser("mode", help="set protection mode (observe, assist, auto)")
    mode_parser.add_argument("value", choices=["observe", "assist", "auto"])
    panic_parser = subparsers.add_parser("panic", help="emergency disable autonomous remediation")
    panic_parser.add_argument("--revert-active", action="store_true", help="also revert active containment actions")
    approve_parser = subparsers.add_parser("approve", help="approve and execute a pending ASSIST action")
    approve_parser.add_argument("action_id", type=str)
    undo_parser = subparsers.add_parser("undo", help="revert an executed containment action")
    undo_parser.add_argument("action_id", type=str)

    audit_parser = subparsers.add_parser("audit", help="inspect or cryptographically verify response audit log")
    audit_parser.add_argument("--limit", type=int, default=25)
    audit_parser.add_argument("--verify", action="store_true", help="verify SHA-256 hash chain integrity")
    audit_parser.add_argument("--path", type=Path, default=None)

    chat_parser = subparsers.add_parser("chat", help="open standalone Aurora Assistant console (loads GPU LLM on demand)")
    chat_parser.add_argument("--ask", type=str, default=None, help="ask one question and exit (unloads immediately)")

    llm_parser = subparsers.add_parser("llm", help="install, inspect, verify, or remove local GPU LLM runtime & GGUF")
    llm_parser.add_argument("action", choices=["status", "verify", "install", "uninstall"], nargs="?", default="status")
    llm_parser.add_argument("--server", type=str, default=None, help="local path or HTTPS URL to CUDA llama-server.exe or zip")
    llm_parser.add_argument("--model", type=str, default=None, help="local path or HTTPS URL to GGUF model")
    llm_parser.add_argument("--model-name", type=str, default=None, help="target GGUF filename")
    llm_parser.add_argument("--server-sha256", type=str, default=None, help="expected SHA-256 pin for llama-server.exe")
    llm_parser.add_argument("--model-sha256", type=str, default=None, help="expected SHA-256 pin for GGUF model")
    llm_parser.add_argument("--llm-dir", type=Path, default=None)

    command_args = list(sys.argv[1:] if argv is None else argv)
    if not command_args or (command_args[0].startswith("-") and command_args[0] not in {"-h", "--help"}):
        command_args.insert(0, "run")
    args = parser.parse_args(command_args)
    is_run = args.command in (None, "run")
    is_plain = bool(getattr(args, "plain", False))
    is_bg = args.command in ("ui", "engine") or (is_run and not is_plain)
    _configure_logging(dashboard=is_bg)

    if is_run:
        mode_val: OperatingMode = str(getattr(args, "mode", "observe")).upper()  # type: ignore[assignment]
        return run(
            tag=getattr(args, "tag", None),
            quiet=True if not is_plain else bool(getattr(args, "quiet", False)),
            plain=is_plain,
            tui=bool(getattr(args, "tui", False)),
            tray=not bool(getattr(args, "no_tray", False)),
            open_gui=True,
            mode=mode_val,
        )
    if args.command == "ui":
        mode_ui: OperatingMode = str(getattr(args, "mode", "observe")).upper()  # type: ignore[assignment]
        return run(quiet=True, tray=True, open_gui=True, tab=str(args.tab), mode=mode_ui)
    if args.command == "engine":
        mode_eng: OperatingMode = str(getattr(args, "mode", "observe")).upper()  # type: ignore[assignment]
        return run(
            tag=getattr(args, "tag", None),
            quiet=True,
            tray=not bool(getattr(args, "no_tray", False)),
            open_gui=False,
            mode=mode_eng,
        )
    if args.command == "stop":
        return cmd_stop()
    if args.command == "alerts":
        if args.limit < 0:
            parser.error("--limit must be non-negative")
        return show_alerts(args.limit)
    if args.command == "status":
        return show_status()
    if args.command == "health":
        return cmd_health()
    if args.command == "incidents":
        return cmd_incidents(args)
    if args.command == "train":
        return cmd_train(args)
    if args.command == "models":
        return cmd_models(args)
    if args.command in {"actions", "mode", "panic", "approve", "undo"}:
        return cmd_response(args)
    if args.command == "audit":
        return cmd_audit(args)
    if args.command == "chat":
        return cmd_chat(args)
    if args.command == "llm":
        return cmd_llm(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
