"""Live Textual dashboard and pure presentation/command helpers."""

from __future__ import annotations

import os
import shlex
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Optional, Sequence

import psutil
from rich.text import Text
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Grid, Vertical
from textual.screen import Screen
from textual.widgets import DataTable, Input, RichLog, Static

from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.collector_v2 import set_workload_tag
from Data.storage import MetricsDB
from aurora.assistant.policy import ActionProposal
from aurora.assistant.service import AssistantService
from aurora.incidents import Incident
from config import AURORA_RSS_BUDGET_MB


_BAR_FULL = "█"
_BAR_EMPTY = "░"
_SPARK_CHARS = "▁▂▃▄▅▆▇█"
_VALID_TAGS = {"idle", "gaming", "compile", "browsing", "stress"}
_VALID_FILTERS = {"info", "warn", "crit", "all"}
_VALID_MODES = {"observe", "assist", "auto"}
_SEVERITY_NAMES = {"warn": "warning", "crit": "critical"}
_SEVERITY_COLORS = {"critical": "bold red", "warning": "yellow", "info": "cyan"}


@dataclass(frozen=True)
class ParsedCommand:
    name: str
    argument: Optional[str] = None


def parse_command(line: str) -> Optional[ParsedCommand]:
    """Parse a command line without performing I/O or changing application state."""
    try:
        parts = shlex.split(line)
    except ValueError as exc:
        raise ValueError("Unclosed quote.") from exc
    if not parts:
        return None

    name = parts[0].lower()
    args = parts[1:]
    no_arg = {
        "status", "pause", "resume", "clear", "help", "quit",
        "panic", "unpanic", "models", "health", "workloads", "chat",
    }
    if name in no_arg and not args:
        return ParsedCommand(name)
    if name == "ask" and args:
        return ParsedCommand(name, " ".join(args))
    if name == "tag" and len(args) == 1 and args[0].lower() in _VALID_TAGS:
        return ParsedCommand(name, args[0].lower())
    if name == "mode" and len(args) == 1 and args[0].lower() in _VALID_MODES:
        return ParsedCommand(name, args[0].lower())
    if name == "filter" and len(args) == 1 and args[0].lower() in _VALID_FILTERS:
        return ParsedCommand(name, args[0].lower())
    if name in {"alerts", "incidents", "actions"} and len(args) <= 1:
        if not args:
            return ParsedCommand(name)
        if args[0].isdigit():
            return ParsedCommand(name, args[0])
    if name in {"normal", "dismiss", "inspect"} and len(args) <= 1:
        return ParsedCommand(name, args[0] if args else None)
    if name in {"approve", "reject", "undo"} and len(args) == 1:
        return ParsedCommand(name, args[0])
    if name in {
        "tag", "mode", "filter", "alerts", "incidents", "actions",
        "normal", "dismiss", "inspect", "approve", "reject", "undo", "ask",
    }:
        raise ValueError(f"Invalid arguments for {name}. Type help.")
    raise ValueError(f"Unknown command '{parts[0]}'. Type help.")


def ellipsize(value: object, width: int) -> str:
    """Return a single-line value clipped to a terminal-cell approximation."""
    text = " ".join(str(value).split())
    if width <= 0:
        return ""
    if len(text) <= width:
        return text
    if width == 1:
        return "…"
    return text[: width - 1] + "…"


def usage_bar(percent: Optional[float], width: int = 20) -> Text:
    """Render a correctly scaled bar; 0% is empty and 9% fills about 9%."""
    if width <= 0:
        return Text()
    if percent is None:
        return Text(_BAR_EMPTY * width, style="dim")
    bounded = max(0.0, min(100.0, float(percent)))
    filled = min(width, int(round(width * bounded / 100.0)))
    return Text(_BAR_FULL * filled + _BAR_EMPTY * (width - filled), style="green")


def sparkline(values: Sequence[float], width: int = 28) -> Text:
    """Render a compact history line, downsampled to the requested width."""
    if width <= 0:
        return Text()
    samples = [float(value) for value in values if value is not None]
    if not samples:
        return Text("·" * width, style="dim")
    if len(samples) == 1:
        samples *= width
    elif len(samples) > width:
        samples = [
            samples[round(i * (len(samples) - 1) / (width - 1))]
            for i in range(width)
        ] if width > 1 else [samples[-1]]
    low, high = min(samples), max(samples)
    span = high - low
    chars = []
    for value in samples:
        index = 0 if span == 0 else round((value - low) * 7 / span)
        chars.append(_SPARK_CHARS[max(0, min(7, index))])
    return Text("".join(chars), style="cyan")


def header_text(
    machine_id: str,
    tag: str,
    timestamp: str,
    uptime_seconds: int,
    module_b: str,
    collector_cpu: Optional[float],
    collector_rss_mb: Optional[float],
    *,
    mode: str = "OBSERVE",
    emergency_disabled: bool = False,
    workload: Optional[str] = None,
    workload_confidence: Optional[float] = None,
    behavioral_status: str = "learning",
    ml_state: str = "baseline-only",
) -> Text:
    hours, remainder = divmod(max(0, uptime_seconds), 3600)
    minutes, seconds = divmod(remainder, 60)
    cpu = "N/A" if collector_cpu is None else f"{collector_cpu:.1f}%"
    rss = "N/A" if collector_rss_mb is None else f"{collector_rss_mb:.0f}MB"
    mode_badge = "PANIC/OBSERVE" if emergency_disabled else mode
    wl_part = (
        f"wl={workload}({int(round((workload_confidence or 0.0) * 100))}%)"
        if workload
        else f"wl={tag}"
    )
    style = "bold red" if emergency_disabled else ("bold yellow" if mode == "AUTO" else "bold cyan")
    return Text(
        f"AURORA {machine_id} MODE={mode_badge} {wl_part} tag={tag} "
        f"state={behavioral_status} {timestamp} up {hours}:{minutes:02d}:{seconds:02d} "
        f"{module_b} ML:{ml_state} self:{cpu}/{rss}",
        style=style,
        no_wrap=True,
        overflow="ellipsis",
    )


def defense_summary_text(
    defense_state: Any,
    *,
    process_count: int,
    open_incidents: int = 0,
    pending_actions: int = 0,
) -> Text:
    """Render compact 2-line operational defense, workload, ML, and incident card."""
    if defense_state is None:
        return Text(f"DEFENSE OBSERVE  Procs: {process_count}\nML: baseline-only  Inc: 0", style="dim")
    mode = "PANIC/OBSERVE" if defense_state.emergency_disabled else defense_state.mode
    ml_state = defense_state.ml_status.get("state", "baseline-only")
    models_cnt = len(defense_state.ml_status.get("anomaly_models", {}))
    if defense_state.ml_status.get("workload_model"):
        models_cnt += 1
    wl_conf = int(round(defense_state.workload_confidence * 100))
    mode_style = "bold red" if defense_state.emergency_disabled else ("bold yellow" if mode == "AUTO" else "bold green")
    state_style = "bold red" if defense_state.behavioral_status == "anomalous" else "cyan"
    return Text.assemble(
        (f"DEFENSE {mode}", mode_style),
        (f" ({defense_state.overall_health}) ", "dim"),
        (f"{defense_state.behavioral_status}\n", state_style),
        (f"ML:{ml_state}({models_cnt},{defense_state.latest_inference_ms:.1f}ms) ", "bold"),
        (f"WL:{defense_state.workload}({wl_conf}%) ", "cyan"),
        (f"Incidents: {open_incidents} Pend:{pending_actions}", "yellow" if (open_incidents or pending_actions) else "dim"),
    )


def cpu_text(
    snapshot: Optional[SystemSnapshotV2],
    history: Sequence[SystemSnapshotV2],
    width: int = 36,
) -> Text:
    if snapshot is None:
        return Text("CPU  N/A\nNo telemetry samples yet.", style="dim")
    core_levels = "".join(
        _SPARK_CHARS[max(0, min(7, round(max(0.0, min(float(value), 100.0)) * 7 / 100)))]
        for value in snapshot.cpu_per_core_pct
    )
    temperature = (
        f"{snapshot.cpu_package_temp_c:.1f}°C"
        if snapshot.cpu_package_temp_c is not None
        else "N/A"
    )
    lines = [
        Text.assemble(
            ("CPU ", "bold"),
            (f"{snapshot.cpu_pct:.1f}%  ", "bold"),
            sparkline([sample.cpu_pct for sample in history], max(8, width - 12)),
        )
    ]
    lines.append(Text(f"Per-core: {core_levels}  temp {temperature}", style="dim"))
    return _join_lines(lines)


def gpu_text(snapshot: Optional[SystemSnapshotV2]) -> Text:
    if snapshot is None or snapshot.gpu_util_pct is None:
        return Text("GPU  N/A\nGPU metrics unavailable.", style="dim")
    memory = (
        f"{snapshot.gpu_mem_used_mb:.0f}/{snapshot.gpu_mem_total_mb:.0f} MB"
        if snapshot.gpu_mem_used_mb is not None and snapshot.gpu_mem_total_mb
        else "N/A"
    )
    return Text(
        f"GPU {snapshot.gpu_util_pct:.1f}%  VRAM {memory}\n"
        f"Temp {format_optional(snapshot.gpu_temp_c, '°C')}  "
        f"Power {format_optional(snapshot.gpu_power_w, ' W')}",
        no_wrap=True,
        overflow="ellipsis",
    )


def memory_text(snapshot: Optional[SystemSnapshotV2]) -> Text:
    if snapshot is None:
        return Text("MEM  N/A", style="dim")
    return Text.assemble(
        (f"MEM {snapshot.ram_pct:.1f}%  ", "bold"),
        usage_bar(snapshot.ram_pct, 20),
        (f"\n{snapshot.ram_used_mb:.0f}/{snapshot.ram_total_mb:.0f} MB", "dim"),
    )


def disk_text(snapshot: Optional[SystemSnapshotV2]) -> Text:
    if snapshot is None:
        return Text("DISK  N/A", style="dim")
    return Text.assemble(
        (f"DISK {snapshot.disk_pct:.1f}%  ", "bold"),
        usage_bar(snapshot.disk_pct, 20),
        (f"\n{snapshot.disk_free_gb:.1f}/{snapshot.disk_total_gb:.1f} GB free", "dim"),
    )


def network_text(snapshot: Optional[SystemSnapshotV2], history: Sequence[SystemSnapshotV2]) -> Text:
    if snapshot is None:
        return Text("NET  N/A", style="dim")
    return Text.assemble(
        (f"NET {snapshot.bandwidth_kbps:.1f} kbps ", "bold"),
        sparkline([sample.bandwidth_kbps for sample in history], 14),
        (f"\n{snapshot.packet_rate_pps:.1f} packets/s", "dim"),
    )


def format_alert_time(timestamp: str) -> str:
    """Extract clean HH:MM:SS from ISO-8601 (with ms/tz) or space-separated timestamps."""
    text = (timestamp or "").strip()
    if not text:
        return "--:--:--"
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return dt.astimezone().strftime("%H:%M:%S") if dt.tzinfo is not None else dt.strftime("%H:%M:%S")
    except ValueError:
        if "T" in text:
            return text.split("T", 1)[1][:8]
        return text[-8:]


def format_alert_title(alert: Alert, width: int = 52) -> str:
    """Include short target filename when present so file alerts are immediately clear."""
    path = alert.signals.get("path") if isinstance(alert.signals, dict) else None
    if path:
        name = str(path).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
        if name and name not in alert.title:
            return ellipsize(f"{alert.title}: {name}", width)
    return ellipsize(alert.title, width)


def process_rows(
    snapshot: Optional[SystemSnapshotV2],
) -> list[tuple[str, str, str, str, str]]:
    """Build bounded, non-wrapping rows combining top CPU and GPU processes."""
    if snapshot is None:
        return []
    cpu_by_pid = {proc.pid: proc for proc in snapshot.top_cpu_processes if proc.pid != 0}
    gpu_by_pid = {proc.pid: proc for proc in snapshot.top_gpu_processes if proc.pid != 0}
    ordered = list(dict.fromkeys([*cpu_by_pid, *gpu_by_pid]))
    rows = []
    for pid in ordered[:10]:
        cpu = cpu_by_pid.get(pid)
        gpu = gpu_by_pid.get(pid)
        process = cpu or gpu
        if process is None:
            continue
        cpu_percent = min(max(cpu.cpu_percent, 0.0), 100.0) if cpu else None
        gpu_mb = f"{gpu.gpu_memory_mb:.0f}" if gpu and gpu.gpu_memory_mb is not None else "—"
        rows.append(
            (
                str(pid),
                ellipsize(process.name, 24),
                "—" if cpu_percent is None else f"{cpu_percent:.1f}",
                gpu_mb,
                "CPU" if cpu else "GPU",
            )
        )
    return rows


def filtered_alerts(alerts: Sequence[Alert], severity_filter: str) -> list[Alert]:
    if severity_filter == "all":
        return list(alerts)
    severity = _SEVERITY_NAMES.get(severity_filter, severity_filter)
    return [alert for alert in alerts if alert.severity.lower() == severity]


def alert_counts(alerts: Sequence[Alert]) -> dict[str, int]:
    counts = {"critical": 0, "warning": 0, "info": 0}
    for alert in alerts:
        counts[alert.severity.lower()] = counts.get(alert.severity.lower(), 0) + 1
    return counts


def format_optional(value: Optional[float], suffix: str) -> str:
    return "N/A" if value is None else f"{value:.1f}{suffix}"


def _join_lines(lines: Sequence[Text]) -> Text:
    output = Text()
    for index, line in enumerate(lines):
        if index:
            output.append("\n")
        output.append(line)
    return output


class AssistantScreen(Screen[None]):
    """Dedicated full-screen assistant console; loads GPU LLM on open and unloads on Esc."""

    CSS = """
    AssistantScreen { layout: vertical; }
    #asst-header { height: 1; padding: 0 1; background: $primary-darken-2; }
    #asst-context { height: 1; padding: 0 1; color: $text-muted; }
    #chat-log { height: 1fr; border: round $primary; padding: 0 1; }
    #proposal-bar { height: auto; min-height: 1; padding: 0 1; color: $warning; }
    #chat-input { height: 3; }
    """
    BINDINGS = [
        Binding("escape", "close_assistant", "Close & Unload", show=False),
    ]

    def __init__(self, service: AssistantService) -> None:
        super().__init__()
        self.service = service
        self._active_proposal: Optional[ActionProposal] = None

    def compose(self) -> ComposeResult:
        yield Static("AURORA ASSISTANT — loading...", id="asst-header")
        yield Static("", id="asst-context")
        log = RichLog(id="chat-log", wrap=True, highlight=False, markup=False, max_lines=500)
        log.border_title = "AURORA ASSISTANT [Esc: close & unload GPU worker]"
        yield log
        yield Static("", id="proposal-bar")
        yield Input(
            placeholder="Ask Aurora about incidents, alerts, processes, or type /approve /reject /undo /unload /exit",
            id="chat-input",
        )

    def on_mount(self) -> None:
        decision = self.service.open_session()
        log = self.query_one("#chat-log", RichLog)
        if decision.allowed:
            log.write(Text(f"[System] Local GPU LLM ready on RTX VRAM ({decision.reason}).", style="bold green"))
        else:
            log.write(Text(f"[System] Grounded zero-weight mode active: {decision.reason}", style="yellow"))
        self._refresh_bars()
        self.set_interval(2.0, self._tick)
        self.query_one("#chat-input", Input).focus()

    def on_unmount(self) -> None:
        self.service.close_session()

    def _tick(self) -> None:
        if self.service.worker.check_idle_timeout():
            self.query_one("#chat-log", RichLog).write(
                Text("[System] LLM worker auto-unloaded after idle timeout (0 MB VRAM).", style="dim")
            )
        self._refresh_bars()

    def _refresh_bars(self) -> None:
        wt = self.service.worker_telemetry()
        rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
        wl = self.service._current_workload()
        mode = self.service._response_engine().mode
        if wt.running:
            llm_part = f"GPU:{wt.model_name or 'active'} ({wt.host_rss_mb:.0f}MB worker RAM)"
            hdr_style = "bold green"
        else:
            llm_part = f"GROUNDED ({wt.state}: {wt.reason})"
            hdr_style = "bold cyan"
        self.query_one("#asst-header", Static).update(
            Text(f"AURORA ASSISTANT  MODE={mode}  WL={wl}  LLM={llm_part}  [Esc: Close & Unload]", style=hdr_style, no_wrap=True, overflow="ellipsis")
        )
        vram_txt = f"{wt.vram_free_mb:.0f} MB free VRAM" if wt.vram_free_mb is not None else "No NVIDIA GPU"
        self.query_one("#asst-context", Static).update(
            Text(
                f"Aurora RSS: {rss_mb:.1f} / {AURORA_RSS_BUDGET_MB:.0f} MB  |  {vram_txt}  |  Worker PID: {wt.pid or 'none'}",
                style="dim",
                no_wrap=True,
                overflow="ellipsis",
            )
        )
        if self._active_proposal and self._active_proposal.policy_status == "pending" and self._active_proposal.action_id:
            p = self._active_proposal
            self.query_one("#proposal-bar", Static).update(
                Text(
                    f"PROPOSED [{p.action_id}]: {p.action_type} -> {p.target}  |  Type /approve {p.action_id} or /reject {p.action_id}",
                    style="bold yellow",
                )
            )
        else:
            self.query_one("#proposal-bar", Static).update(Text("", style="dim"))

    def action_close_assistant(self) -> None:
        self.service.close_session()
        self.app.pop_screen()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        text = event.value.strip()
        event.input.value = ""
        if not text:
            return
        log = self.query_one("#chat-log", RichLog)
        if text.startswith("/"):
            self._handle_slash(text)
            self._refresh_bars()
            return

        log.write(Text.assemble(("You: ", "bold cyan"), (text, "")))
        reply = self.service.ask(text)
        badge = "Aurora [GPU]: " if reply.backend == "gpu" else "Aurora [grounded]: "
        log.write(Text.assemble((badge, "bold green" if reply.backend == "gpu" else "bold magenta"), (reply.text, "")))
        for prop in reply.proposals:
            if prop.policy_status == "pending" and prop.action_id:
                self._active_proposal = prop
                log.write(
                    Text(
                        f"  -> Proposal queued [{prop.action_id}] ({prop.action_type}): {prop.reason} "
                        f"| Approve with /approve {prop.action_id} or reject with /reject {prop.action_id}",
                        style="bold yellow",
                    )
                )
            else:
                log.write(Text(f"  -> Proposal {prop.policy_status}: {prop.policy_reason}", style="red"))
        self._refresh_bars()

    def _handle_slash(self, cmd: str) -> None:
        parts = cmd[1:].strip().split()
        if not parts:
            return
        verb = parts[0].lower()
        arg = parts[1] if len(parts) > 1 else None
        log = self.query_one("#chat-log", RichLog)
        if verb in {"exit", "quit", "close"}:
            self.action_close_assistant()
        elif verb == "clear":
            log.clear()
        elif verb == "unload":
            unloaded = self.service.worker.unload(reason="operator_request")
            log.write(Text("LLM worker unloaded (0 MB VRAM)." if unloaded else "LLM worker was not running.", style="dim"))
        elif verb == "approve":
            target_id = arg or (self._active_proposal.action_id if self._active_proposal else None)
            if not target_id:
                log.write(Text("No pending proposal ID specified.", style="red"))
                return
            try:
                rec = self.service.approve(target_id, actor="assistant-ui")
                log.write(Text(f"Approved & executed [{rec.action_id}] {rec.action_type} -> {rec.status} (undo: /undo {rec.action_id})", style="bold green"))
                self._active_proposal = None
            except (KeyError, ValueError, PermissionError) as exc:
                log.write(Text(f"Approve failed: {exc}", style="red"))
        elif verb == "reject":
            target_id = arg or (self._active_proposal.action_id if self._active_proposal else None)
            if not target_id:
                log.write(Text("No pending proposal ID specified.", style="red"))
                return
            try:
                rec = self.service.reject(target_id, actor="assistant-ui")
                log.write(Text(f"Rejected proposal [{rec.action_id}].", style="yellow"))
                self._active_proposal = None
            except KeyError as exc:
                log.write(Text(f"Reject failed: {exc}", style="red"))
        elif verb == "undo" and arg:
            try:
                rec = self.service.undo(arg, actor="assistant-ui")
                log.write(Text(f"Reverted [{rec.action_id}] {rec.action_type}.", style="bold cyan"))
            except (KeyError, ValueError, OSError, RuntimeError) as exc:
                log.write(Text(f"Undo failed: {exc}", style="red"))
        else:
            log.write(Text("Commands: /approve [id]  /reject [id]  /undo <id>  /unload  /clear  /exit", style="dim"))


class AuroraApp(App[None]):
    """Interactive, live dashboard. Storage reads run on the Textual thread."""

    TITLE = "Aurora"
    CSS = """
    Screen { layout: vertical; }
    #header { height: 1; padding: 0 1; }
    #warning-strip { height: 1; padding: 0 1; color: $warning; }
    #metrics-grid { height: 1fr; min-height: 10; grid-size: 3 2; grid-columns: 1fr 1fr 1fr; grid-rows: 1fr 1fr; }
    #tables-grid { height: 1fr; min-height: 10; grid-size: 2 1; grid-columns: 1fr 1fr; }
    .metric { border: round $primary; padding: 0 1; height: 1fr; overflow: hidden; }
    .table-panel { border: round $primary; height: 1fr; }
    .table-title { height: 1; padding: 0 1; color: $accent; text-style: bold; }
    DataTable { height: 1fr; }
    #console { height: 7; border: round $secondary; }
    #command { height: 3; }
    """
    BINDINGS = [
        Binding("q", "quit_app", "Quit", show=False),
        Binding("a", "open_assistant", "Assistant", show=False),
        Binding("n", "mark_normal", "Normal", show=False),
        Binding("d", "dismiss_alert", "Dismiss", show=False),
        Binding("p", "toggle_pause", "Pause", show=False),
        Binding("i", "inspect_latest_incident", "Inspect", show=False),
        Binding("c", "toggle_console", "Console", show=False),
        Binding("x", "emergency_panic", "Panic", show=False),
        Binding("escape", "cancel_command", "Cancel", show=False),
    ]

    def __init__(
        self,
        storage: MetricsDB,
        *,
        machine_id: str = "laptop",
        monitor: object = None,
        defense_engine: Any = None,
        assistant_service: Optional[AssistantService] = None,
        warning_provider: Optional[Callable[[], Sequence[str]]] = None,
        tag_setter: Callable[[str], bool] = set_workload_tag,
        collector_failed: Optional[threading.Event] = None,
    ) -> None:
        super().__init__()
        self.storage = storage
        self.machine_id = machine_id
        self.monitor = monitor
        self.defense_engine = defense_engine
        self.assistant_service = assistant_service
        self.warning_provider = warning_provider or (lambda: ())
        self.tag_setter = tag_setter
        self.collector_failed = collector_failed
        self.started_at = time.monotonic()
        self.paused = False
        self.console_expanded = False
        self.severity_filter = "all"
        self.alert_limit = 500
        self.latest: Optional[SystemSnapshotV2] = None
        self.history: list[SystemSnapshotV2] = []
        self.alerts: list[Alert] = []
        self.visible_alerts: list[Alert] = []
        self.incidents: list[Incident] = []
        self._cmd_history: list[str] = []
        self._cmd_hist_idx: int = -1

    def compose(self) -> ComposeResult:
        yield Static("Aurora - waiting for telemetry", id="header")
        yield Static("No warnings", id="warning-strip")
        with Grid(id="metrics-grid"):
            yield Static("CPU  N/A", id="cpu", classes="metric")
            yield Static("GPU  N/A", id="gpu", classes="metric")
            yield Static("MEM  N/A", id="mem", classes="metric")
            yield Static("DISK  N/A", id="disk", classes="metric")
            yield Static("NET  N/A", id="net", classes="metric")
            yield Static("Processes", id="process-summary", classes="metric")
        with Grid(id="tables-grid"):
            with Vertical(classes="table-panel"):
                yield Static("PROCESSES — top CPU and GPU", classes="table-title")
                table: DataTable[Text] = DataTable(id="processes", cursor_type="row", zebra_stripes=True)
                table.add_columns("PID", "Process", "CPU %", "GPU MB", "Source")
                yield table
            with Vertical(classes="table-panel"):
                yield Static("ALERTS", id="alerts-title", classes="table-title")
                alert_table: DataTable[Text] = DataTable(id="alerts", cursor_type="row", zebra_stripes=True)
                alert_table.add_columns("Time", "Severity", "Alert")
                yield alert_table
        console = RichLog(id="console", wrap=True, highlight=False, markup=False, max_lines=500)
        console.border_title = "CONSOLE [c: expand | : or / for commands]"
        yield console
        yield Input(
            placeholder=": or / commands (help) | a Assistant  i Inspect  p Pause  n Normal  d Dismiss  c Console  x Panic  q Quit",
            id="command",
        )

    def on_mount(self) -> None:
        self.query_one("#command", Input).blur()
        self._apply_responsive_layout(self.size.height)
        self.refresh_data()
        self.set_interval(1.0, self.refresh_data)

    def on_unmount(self) -> None:
        if self.assistant_service is not None:
            self.assistant_service.close_session()

    def on_resize(self, event: events.Resize) -> None:
        self._apply_responsive_layout(event.size.height)

    def _apply_responsive_layout(self, height: int) -> None:
        if not self.is_running:
            return
        # 3 responsive tiers: tiny (<=24), standard Windows Terminal (25..35), tall (>=36)
        if height <= 24:
            console_h = 8 if self.console_expanded else 5
            sizes: dict[str, int | str] = {
                "#header": 1,
                "#warning-strip": 1,
                "#metrics-grid": 6 if self.console_expanded else 8,
                "#tables-grid": 5 if self.console_expanded else 6,
                "#console": console_h,
                "#command": 3,
            }
            grid_min = 5 if self.console_expanded else 6
        elif height < 36:
            console_h = min(14, max(8, height // 2)) if self.console_expanded else 8
            sizes = {
                "#header": 1,
                "#warning-strip": 1,
                "#metrics-grid": 8,
                "#tables-grid": "1fr",
                "#console": console_h,
                "#command": 3,
            }
            grid_min = 6
        else:
            console_h = 16 if self.console_expanded else 9
            sizes = {
                "#header": 1,
                "#warning-strip": 1,
                "#metrics-grid": "1fr",
                "#tables-grid": "1fr",
                "#console": console_h,
                "#command": 3,
            }
            grid_min = 10

        for widget_id, widget_height in sizes.items():
            widget = self.query_one(widget_id)
            widget.styles.height = widget_height
            if widget_id in {"#metrics-grid", "#tables-grid"}:
                widget.styles.min_height = grid_min if widget_height == "1fr" else int(widget_height)
            elif isinstance(widget_height, int):
                widget.styles.min_height = widget_height

        console = self.query_one("#console", RichLog)
        console.border_title = (
            "CONSOLE [expanded — press c to shrink]"
            if self.console_expanded
            else "CONSOLE [press c to expand | :help for commands]"
        )

    def on_key(self, event: events.Key) -> None:
        cmd = self.query_one("#command", Input)
        if event.character in {":", "/"} and self.focused is not cmd:
            event.stop()
            cmd.focus()
            return
        if self.focused is cmd and self._cmd_history:
            if event.key == "up":
                event.stop()
                if self._cmd_hist_idx < 0:
                    self._cmd_hist_idx = len(self._cmd_history) - 1
                elif self._cmd_hist_idx > 0:
                    self._cmd_hist_idx -= 1
                cmd.value = self._cmd_history[self._cmd_hist_idx]
                cmd.cursor_position = len(cmd.value)
            elif event.key == "down":
                event.stop()
                if self._cmd_hist_idx >= 0 and self._cmd_hist_idx + 1 < len(self._cmd_history):
                    self._cmd_hist_idx += 1
                    cmd.value = self._cmd_history[self._cmd_hist_idx]
                else:
                    self._cmd_hist_idx = -1
                    cmd.value = ""
                cmd.cursor_position = len(cmd.value)

    def refresh_data(self) -> None:
        if self.collector_failed is not None and self.collector_failed.is_set():
            self.exit()
            return
        if self.paused:
            return
        self.latest = self.storage.get_latest(self.machine_id)
        self.history = list(reversed(self.storage.query(machine_id=self.machine_id, limit=60)))
        self.alerts = self.storage.get_alerts(limit=self.alert_limit)
        if self.defense_engine is not None:
            self.incidents = self.defense_engine.incidents.get_incidents(limit=100, include_closed=False)
        else:
            self.incidents = []
        self._render_widgets()

    def _render_widgets(self) -> None:
        timestamp = datetime.now().strftime("%H:%M:%S")
        module_b = "Module B: starting"
        if self.monitor is not None:
            if getattr(self.monitor, "is_active", False):
                module_b = f"Module B: active ({getattr(self.monitor, 'watched_root_count', 0)} roots)"
            elif getattr(self.monitor, "_worker", None) is not None:
                module_b = "Module B: stopped"

        dstate = self.defense_engine.state_snapshot() if self.defense_engine is not None else None
        pending_actions = (
            sum(1 for a in self.defense_engine.response.list_actions(limit=100) if a.status == "pending")
            if self.defense_engine is not None
            else 0
        )

        self.query_one("#header", Static).update(
            header_text(
                self.machine_id,
                self.latest.workload_tag if self.latest else "idle",
                timestamp,
                int(time.monotonic() - self.started_at),
                module_b,
                self.latest.collector_cpu_pct if self.latest else None,
                self.latest.collector_rss_mb if self.latest else None,
                mode=dstate.mode if dstate else "OBSERVE",
                emergency_disabled=dstate.emergency_disabled if dstate else False,
                workload=dstate.workload if dstate else None,
                workload_confidence=dstate.workload_confidence if dstate else None,
                behavioral_status=dstate.behavioral_status if dstate else "learning",
                ml_state=dstate.ml_status.get("state", "baseline-only") if dstate else "baseline-only",
            )
        )
        warnings = list(self.warning_provider())
        warning = warnings[-1] if warnings else "No WARNING+ messages"
        if self.latest is not None and self.latest.cpu_package_temp_c is None:
            lhm_msg = "CPU temp: N/A (LibreHardwareMonitor not running)"
            if warnings and lhm_msg not in warnings[-1]:
                warning = f"{lhm_msg} | {warnings[-1]}"
            else:
                warning = lhm_msg
        self.query_one("#warning-strip", Static).update(
            Text(warning, no_wrap=True, overflow="ellipsis")
        )
        self.query_one("#cpu", Static).update(cpu_text(self.latest, self.history))
        self.query_one("#gpu", Static).update(gpu_text(self.latest))
        self.query_one("#mem", Static).update(memory_text(self.latest))
        self.query_one("#disk", Static).update(disk_text(self.latest))
        self.query_one("#net", Static).update(network_text(self.latest, self.history))

        process_table = self.query_one("#processes", DataTable)
        process_table.clear()
        process_rows_data = process_rows(self.latest)
        self.query_one("#process-summary", Static).update(
            defense_summary_text(
                dstate,
                process_count=len(process_rows_data),
                open_incidents=len(self.incidents),
                pending_actions=pending_actions,
            )
        )
        for row in process_rows_data:
            process_table.add_row(*(self._cell(value) for value in row))

        counts = alert_counts(self.alerts)
        inc_suffix = f"  |  INCIDENTS {len(self.incidents)}" if self.defense_engine is not None else ""
        self.query_one("#alerts-title", Static).update(
            f"ALERTS  {counts['critical']} crit  {counts['warning']} warn  {counts['info']} info{inc_suffix}"
        )
        self.visible_alerts = filtered_alerts(self.alerts, self.severity_filter)
        alert_table = self.query_one("#alerts", DataTable)
        alert_table.clear()
        for alert in self.visible_alerts:
            severity = alert.severity.lower()
            style = _SEVERITY_COLORS.get(severity, "white")
            alert_table.add_row(
                self._cell(format_alert_time(alert.timestamp), "dim"),
                self._cell(severity, style),
                self._cell(format_alert_title(alert, 52)),
                key=alert.id,
            )

    @staticmethod
    def _cell(value: str, style: str = "") -> Text:
        return Text(value, style=style, no_wrap=True, overflow="ellipsis")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        line = event.value.strip().lstrip(":/").strip()
        event.input.value = ""
        event.input.blur()
        self._cmd_hist_idx = -1
        if line:
            self._cmd_history.append(line)
            if len(self._cmd_history) > 50:
                self._cmd_history.pop(0)
        try:
            command = parse_command(line)
        except ValueError as exc:
            self.write_console(str(exc), style="red")
            return
        if command is not None:
            self.execute_command(command)

    def _require_defense(self) -> Any:
        if self.defense_engine is None:
            self.write_console("Defense engine is not active in this session.")
        return self.defense_engine

    def execute_command(self, command: ParsedCommand) -> None:
        name, argument = command.name, command.argument
        if name == "help":
            self._write_help()
        elif name == "status":
            if self.latest is None:
                self.write_console("No telemetry samples yet.")
            else:
                mode_str = f" MODE={self.defense_engine.response.mode}" if self.defense_engine else ""
                self.write_console(
                    f"{self.latest.timestamp} CPU {self.latest.cpu_pct:.1f}% "
                    f"MEM {self.latest.ram_pct:.1f}% DISK {self.latest.disk_pct:.1f}%{mode_str}"
                )
        elif name in {"mode", "panic", "unpanic", "incidents", "inspect", "actions", "approve", "reject", "undo", "models", "health", "workloads"}:
            engine = self._require_defense()
            if engine is None:
                return
            self._execute_defense_command(engine, name, argument)
        elif name == "alerts":
            self.alert_limit = max(1, int(argument)) if argument else 500
            self.refresh_data()
            self.write_console(f"Showing up to {self.alert_limit} alerts.")
        elif name == "tag" and argument:
            if self.tag_setter(argument):
                if self.defense_engine is not None:
                    self.defense_engine.workload_engine.set_manual_override(argument)
                self.write_console(f"Workload tag set to {argument}.")
                self.refresh_data()
            else:
                self.write_console(f"Could not set workload tag: {argument}.")
        elif name == "filter" and argument:
            self.severity_filter = argument
            self._render_widgets()
            self.write_console(f"Alert filter: {argument}.")
        elif name == "pause":
            self.paused = True
            self.write_console("Dashboard refresh paused.")
        elif name == "resume":
            self.paused = False
            self.refresh_data()
            self.write_console("Dashboard refresh resumed.")
        elif name == "chat":
            self.action_open_assistant()
        elif name == "ask" and argument:
            svc = self._get_assistant_service()
            reply = svc.ask(argument)
            self.write_console(f"Aurora [{reply.backend}]: {reply.text}")
            for prop in reply.proposals:
                if prop.policy_status == "pending" and prop.action_id:
                    self.write_console(f"Proposal [{prop.action_id}] {prop.action_type}: {prop.reason} (approve {prop.action_id})", style="yellow")
        elif name == "clear":
            self.query_one("#console", RichLog).clear()
        elif name in {"normal", "dismiss"}:
            self._update_alert(name, argument)
        elif name == "quit":
            self.exit()

    def _execute_defense_command(self, engine: Any, name: str, argument: Optional[str]) -> None:
        if name == "mode" and argument:
            try:
                new_mode = engine.response.set_mode(argument, actor="dashboard")
                self.write_console(f"Protection mode switched to {new_mode}.")
                self.refresh_data()
            except (ValueError, RuntimeError) as exc:
                self.write_console(str(exc))
        elif name == "panic":
            cancelled = engine.response.emergency_disable(actor="dashboard")
            self.write_console(
                f"EMERGENCY DISABLE ENGAGED: forced OBSERVE mode (cancelled {cancelled} pending actions)."
            )
            self.refresh_data()
        elif name == "unpanic":
            engine.response.reset_emergency_disable(actor="dashboard")
            self.write_console("Emergency disable cleared; remaining in OBSERVE mode.")
            self.refresh_data()
        elif name == "incidents":
            limit = max(1, int(argument)) if argument else 10
            incs = engine.incidents.get_incidents(limit=limit)
            if not incs:
                self.write_console("No incidents recorded.")
            for inc in incs:
                self.write_console(
                    f"[{inc.id[:8]}] {inc.severity.upper()} conf={inc.confidence:.2f} "
                    f"status={inc.response_status} sources={','.join(inc.sources)} :: {inc.title}"
                )
        elif name == "inspect":
            self._inspect_incident(argument)
        elif name == "actions":
            limit = max(1, int(argument)) if argument else 10
            acts = engine.response.list_actions(limit=limit)
            if not acts:
                self.write_console("No response actions recorded.")
            for act in acts:
                self.write_console(
                    f"[{act.action_id}] {act.status.upper()} {act.action_type} ({act.mode}) "
                    f"inc={act.incident_id[:8]} target={act.target}"
                )
        elif name == "approve" and argument:
            try:
                rec = engine.response.approve_action(argument, actor="dashboard")
                self.write_console(f"Action {rec.action_id} ({rec.action_type}) -> {rec.status}.")
                self.refresh_data()
            except (KeyError, ValueError, PermissionError) as exc:
                self.write_console(f"Approve failed: {exc}")
        elif name == "reject" and argument:
            try:
                rec = engine.response.reject_action(argument, actor="dashboard")
                self.write_console(f"Action {rec.action_id} rejected.")
                self.refresh_data()
            except KeyError as exc:
                self.write_console(f"Reject failed: {exc}")
        elif name == "undo" and argument:
            try:
                rec = engine.response.undo_action(argument, actor="dashboard")
                self.write_console(f"Action {rec.action_id} ({rec.action_type}) reverted.")
                self.refresh_data()
            except (KeyError, ValueError, OSError, RuntimeError) as exc:
                self.write_console(f"Undo failed: {exc}")
        elif name == "models":
            st = engine.ml.status_summary()
            self.write_console(
                f"ML state={st['state']} anomaly={st['anomaly_models']} "
                f"workload={st['workload_model']} blocked_poison={st['blocked_baseline_updates']}"
            )
        elif name == "health":
            ds = engine.state_snapshot()
            parts = [f"{k}={v['state']}" for k, v in sorted(ds.health_summary.items())]
            self.write_console(f"Overall={ds.overall_health} | " + ", ".join(parts))
        elif name == "workloads":
            ds = engine.state_snapshot()
            profs = [
                f"{k}:{v['samples']}{'*' if v['mature'] else ''}"
                for k, v in sorted(ds.baseline_summary.items())
            ]
            self.write_console(
                f"Active={ds.workload}({ds.workload_confidence:.2f}) | Profiles(*=mature): " + ", ".join(profs)
            )

    def _selected_alert_id(self, requested: Optional[str]) -> Optional[str]:
        if requested:
            return next(
                (alert.id for alert in self.alerts if alert.id == requested),
                None,
            )
        table = self.query_one("#alerts", DataTable)
        if 0 <= table.cursor_row < len(self.visible_alerts):
            return self.visible_alerts[table.cursor_row].id
        return None

    def _update_alert(self, action: str, requested: Optional[str]) -> None:
        alert_id = self._selected_alert_id(requested)
        if alert_id is None:
            self.write_console("Select an alert or provide its exact id.")
            return
        if action == "normal":
            changed = self.storage.mark_alert_normal(alert_id)
            result = "marked normal"
        else:
            changed = self.storage.dismiss_alert(alert_id)
            result = "dismissed"
        self.write_console(f"Alert {alert_id} {result}." if changed else "Alert not found.")
        self.refresh_data()

    def _write_help(self) -> None:
        console = self.query_one("#console", RichLog)
        console.write(Text.assemble(("Defense:   ", "bold cyan"), ("mode <observe|assist|auto>  panic  unpanic  models  health  workloads  chat  ask <q>", "")))
        console.write(Text.assemble(("Incidents: ", "bold yellow"), ("incidents [n]  inspect [id]  actions [n]  approve <id>  reject <id>  undo <id>", "")))
        console.write(Text.assemble(("Alerts/UI: ", "bold green"), ("status  alerts [n]  tag <idle|browsing|compile|gaming|stress>  filter <info|warn|crit|all>  normal/dismiss [id]", "")))
        console.write(Text.assemble(("Controls:  ", "bold magenta"), ("pause  resume  clear  quit  |  Keys: a assistant, c expand console, i inspect, p pause, n normal, d dismiss, x panic, q quit", "")))

    def _get_assistant_service(self) -> AssistantService:
        if self.assistant_service is None:
            self.assistant_service = AssistantService(
                self.storage,
                defense_engine=self.defense_engine,
                machine_id=self.machine_id,
            )
        return self.assistant_service

    def action_open_assistant(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self.push_screen(AssistantScreen(self._get_assistant_service()))

    def write_console(self, message: str, *, style: str = "") -> None:
        self.query_one("#console", RichLog).write(Text(message, style=style))

    def action_toggle_console(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self.console_expanded = not self.console_expanded
            self._apply_responsive_layout(self.size.height)

    def action_focus_command(self) -> None:
        self.query_one("#command", Input).focus()

    def action_cancel_command(self) -> None:
        command = self.query_one("#command", Input)
        if self.focused is command:
            command.value = ""
            command.blur()

    def action_quit_app(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self.exit()

    def action_mark_normal(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self._update_alert("normal", None)

    def action_dismiss_alert(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self._update_alert("dismiss", None)

    def _inspect_incident(self, requested: Optional[str]) -> None:
        if self.defense_engine is None:
            self.write_console("Defense engine is not active.")
            return
        incs = self.defense_engine.incidents.get_incidents(limit=100)
        target: Optional[Incident] = None
        if requested:
            target = next((i for i in incs if i.id == requested or i.id.startswith(requested)), None)
        elif incs:
            target = incs[0]
        if target is None:
            self.write_console("No matching incident found.")
            return
        self.write_console(f"=== INCIDENT {target.id[:8]} ({target.severity.upper()}, conf={target.confidence:.2f}) ===")
        self.write_console(target.explanation)
        if target.timeline:
            steps = " -> ".join(f"{e['source']}:{e['rule_id']}" for e in target.timeline[:5])
            self.write_console(f"Timeline: {steps}")

    def action_inspect_latest_incident(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self._inspect_incident(None)

    def action_emergency_panic(self) -> None:
        if self.focused is not self.query_one("#command", Input):
            self.execute_command(ParsedCommand("panic"))

    def action_toggle_pause(self) -> None:
        if self.focused is self.query_one("#command", Input):
            return
        self.paused = not self.paused
        self.write_console("Dashboard refresh paused." if self.paused else "Dashboard refresh resumed.")
        if not self.paused:
            self.refresh_data()


__all__ = [
    "AuroraApp",
    "ParsedCommand",
    "alert_counts",
    "cpu_text",
    "ellipsize",
    "filtered_alerts",
    "parse_command",
    "process_rows",
    "usage_bar",
]
