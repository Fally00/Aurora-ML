"""Authenticated loopback-only IPC server, live ring buffer, and thin RPC client.

Decouples Aurora's always-on headless defense engine from the on-demand Desktop GUI
and thin CLI:
  - Binds strictly to 127.0.0.1 on an ephemeral port (zero network exposure).
  - Requires a per-session cryptographically random Bearer token (`ipc_state.json`).
  - Serves live telemetry from an in-memory 60-sample ring buffer + SSE push stream
    so neither the GUI nor CLI blocks on repeated SQLite polling.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Optional

import psutil

from Core.schema_v2 import SystemSnapshotV2
from Data.collector_v2 import get_collector_health, get_gpu_vram_free_mb, get_sensor_health, set_workload_tag
from Data.eventlog_monitor import _is_elevated
from Data.storage import MetricsDB
from aurora.assistant.installer import (
    DEFAULT_MODEL_NAME,
    DEFAULT_MODEL_SHA256,
    DEFAULT_MODEL_URL,
    DEFAULT_SERVER_SHA256,
    DEFAULT_SERVER_URL,
    LLMInstaller,
    LLMIntegrityError,
)
from aurora.response.policy import ALLOWED_REVERSIBLE_ACTIONS
from aurora.assistant.policy import AssistantPolicy
from aurora.assistant.service import AssistantService
from aurora.health import get_health_registry
from aurora.ml.registry import ModelRegistry
from config import AURORA_RSS_BUDGET_MB, IPC_STATE_PATH, LLM_DIR, MACHINE_ID, MODELS_DIR

LOGGER = logging.getLogger(__name__)


def _static_dir() -> Path:
    return Path(__file__).resolve().parent / "gui" / "static"


def _static_index_path() -> Path:
    return _static_dir() / "index.html"


def _static_logo_path() -> Path:
    return _static_dir() / "logo.png"


class EngineStateCache:
    """Thread-safe 60-second in-memory telemetry ring buffer avoiding SQLite UI polling."""

    def __init__(self, maxlen: int = 60) -> None:
        self._lock = threading.Lock()
        self._snapshots: deque[SystemSnapshotV2] = deque(maxlen=maxlen)

    def push(self, snap: SystemSnapshotV2) -> None:
        with self._lock:
            self._snapshots.append(snap)

    def seed(self, snapshots: list[SystemSnapshotV2]) -> None:
        with self._lock:
            self._snapshots.clear()
            for snap in snapshots[-60:]:
                self._snapshots.append(snap)

    def latest(self) -> Optional[SystemSnapshotV2]:
        with self._lock:
            return self._snapshots[-1] if self._snapshots else None

    def history(self) -> list[SystemSnapshotV2]:
        with self._lock:
            return list(self._snapshots)


@dataclass(frozen=True)
class IPCConnectionInfo:
    """Connection metadata written to `ipc_state.json` by a running Aurora engine."""

    port: int
    token: str
    pid: int
    started_at: str
    elevated: bool = False

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def gui_url(self, *, tab: str = "overview") -> str:
        qs = urllib.parse.urlencode({"token": self.token, "tab": tab})
        return f"{self.base_url}/?{qs}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "port": self.port,
            "token": self.token,
            "pid": self.pid,
            "started_at": self.started_at,
            "elevated": self.elevated,
        }

    @classmethod
    def load(cls, path: str | Path = IPC_STATE_PATH) -> Optional["IPCConnectionInfo"]:
        target = Path(path)
        if not target.exists():
            return None
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            pid = int(raw["pid"])
            if not psutil.pid_exists(pid):
                return None
            return cls(
                port=int(raw["port"]),
                token=str(raw["token"]),
                pid=pid,
                started_at=str(raw.get("started_at", "")),
                elevated=bool(raw.get("elevated", False)),
            )
        except (OSError, ValueError, KeyError, TypeError):
            return None


class AuroraIPCServer:
    """Threaded loopback HTTP + SSE server exposing live Aurora state and controls."""

    def __init__(
        self,
        storage: MetricsDB,
        *,
        defense_engine: Any = None,
        monitor: Any = None,
        machine_id: str = MACHINE_ID,
        state_path: str | Path = IPC_STATE_PATH,
        warning_provider: Optional[Callable[[], list[str]]] = None,
        on_shutdown: Optional[Callable[[], None]] = None,
        assistant_service: Optional[AssistantService] = None,
        models_dir: str = MODELS_DIR,
        llm_dir: str = LLM_DIR,
    ) -> None:
        self.storage = storage
        self.defense_engine = defense_engine
        self.monitor = monitor
        self.machine_id = machine_id
        self.state_path = Path(state_path)
        self.warning_provider = warning_provider or (lambda: [])
        self.on_shutdown = on_shutdown
        self.models_dir = models_dir
        self.llm_dir = llm_dir
        self.started_at_monotonic = time.monotonic()
        self.token = secrets.token_urlsafe(32)
        self.cache = EngineStateCache(maxlen=60)
        self._assistant = assistant_service
        self._assistant_lock = threading.Lock()
        self._llm_install_lock = threading.Lock()
        self._llm_install_status: dict[str, Any] = {"running": False, "message": "", "error": None}
        self._llm_status_lock = threading.Lock()
        self._llm_status_cache: Optional[dict[str, Any]] = None
        self._llm_manifest_sig: Optional[tuple[int, int]] = None
        self._llm_verifying = False
        self._models_cache_lock = threading.Lock()
        self._models_cache: Optional[dict[str, Any]] = None
        self._models_cache_ts: float = 0.0
        self._dismissed_warnings_lock = threading.Lock()
        self._dismissed_warnings: set[str] = set()
        self._elevated = bool(_is_elevated())
        self._stop_event = threading.Event()
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self.info: Optional[IPCConnectionInfo] = None

        # Seed ring buffer with existing recent telemetry so UI renders instantly on open.
        try:
            recent = list(reversed(self.storage.query(machine_id=self.machine_id, limit=60)))
            self.cache.seed(recent)
        except Exception as exc:
            LOGGER.debug("Could not seed IPC ring buffer: %s", exc)

    def on_snapshot(self, snap: SystemSnapshotV2) -> None:
        """Hook called by collector thread to push snapshots into the in-memory ring buffer."""
        self.cache.push(snap)

    def _get_assistant(self) -> AssistantService:
        with self._assistant_lock:
            if self._assistant is None:
                self._assistant = AssistantService(
                    self.storage,
                    defense_engine=self.defense_engine,
                    machine_id=self.machine_id,
                )
            return self._assistant

    def _is_authorized(self, headers: Any, query: dict[str, list[str]]) -> bool:
        auth = str(headers.get("Authorization", "")).strip()
        if auth.lower().startswith("bearer "):
            cand = auth[7:].strip()
            if secrets.compare_digest(cand, self.token):
                return True
        q_tokens = query.get("token") or []
        if q_tokens and secrets.compare_digest(str(q_tokens[0]), self.token):
            return True
        return False

    def _manifest_signature(self) -> Optional[tuple[int, int]]:
        manifest_path = Path(self.llm_dir) / "manifest.json"
        try:
            st = manifest_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _get_cached_llm_status(self) -> dict[str, Any]:
        """Return LLM install status immediately without blocking SSE on 2.4 GB SHA-256 hashing."""
        sig = self._manifest_signature()
        if sig is None:
            with self._llm_status_lock:
                self._llm_manifest_sig = None
                self._llm_status_cache = None
            return LLMInstaller(self.llm_dir).status(verify_hashes=False).to_dict()

        should_verify = False
        with self._llm_status_lock:
            if self._llm_status_cache is not None and self._llm_manifest_sig == sig:
                return dict(self._llm_status_cache)
            if not self._llm_verifying:
                self._llm_verifying = True
                should_verify = True

        if should_verify:
            def _bg_verify(expected_sig: tuple[int, int]) -> None:
                try:
                    verified = LLMInstaller(self.llm_dir).status(verify_hashes=True).to_dict()
                except Exception as exc:
                    verified = {
                        "installed": True,
                        "verified": False,
                        "llm_dir": str(self.llm_dir),
                        "error": str(exc),
                    }
                with self._llm_status_lock:
                    if self._manifest_signature() == expected_sig:
                        self._llm_manifest_sig = expected_sig
                        self._llm_status_cache = verified
                    self._llm_verifying = False

            threading.Thread(
                target=_bg_verify,
                args=(sig,),
                name="aurora-llm-verify",
                daemon=True,
            ).start()

        # Return instant (<1 ms) manifest + file-existence check while background SHA-256 finishes.
        return LLMInstaller(self.llm_dir).status(verify_hashes=False).to_dict()

    def _get_cached_models(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._models_cache_lock:
            if self._models_cache is not None and (now - self._models_cache_ts) < 5.0:
                return dict(self._models_cache)
        models = ModelRegistry(self.models_dir).list_models()
        with self._models_cache_lock:
            self._models_cache = models
            self._models_cache_ts = now
        return dict(models)

    def build_state_payload(self) -> dict[str, Any]:
        """Assemble full real-time dashboard state from in-memory cache + fast reads."""
        snap = self.cache.latest()
        if snap is None:
            snap = self.storage.get_latest(self.machine_id)
        hist = self.cache.history()
        dstate = self.defense_engine.state_snapshot() if self.defense_engine is not None else None
        incidents = (
            self.defense_engine.incidents.get_incidents(limit=50, include_closed=False)
            if self.defense_engine is not None
            else []
        )
        actions = (
            self.defense_engine.response.list_actions(limit=40)
            if self.defense_engine is not None
            else []
        )
        alerts = [
            a for a in self.storage.get_alerts(limit=120, include_dismissed=False)
            if not a.marked_normal
        ]
        models = self._get_cached_models()
        reg_health = {k: v.to_dict() for k, v in get_health_registry().snapshot_all().items()}
        sensors = {k: v.to_dict() for k, v in get_sensor_health().items()}
        col_health = get_collector_health().to_dict()
        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2), 1)

        with self._assistant_lock:
            asst_telemetry = (
                self._assistant.worker_telemetry().to_dict()
                if self._assistant is not None
                else {
                    "running": False,
                    "state": "unloaded",
                    "pid": None,
                    "host_rss_mb": 0.0,
                    "vram_used_mb": 0.0,
                    "vram_free_mb": get_gpu_vram_free_mb(),
                    "model_name": None,
                    "reason": "standby (0 MB VRAM)",
                }
            )

        installer_status = self._get_cached_llm_status()
        installer_status["policy"] = AssistantPolicy.load().to_dict()

        module_b = {
            "active": bool(getattr(self.monitor, "is_active", False)) if self.monitor else False,
            "watched_roots": int(getattr(self.monitor, "watched_root_count", 0)) if self.monitor else 0,
        }

        snap_dict: Optional[dict[str, Any]] = None
        if snap is not None:
            snap_dict = {
                "timestamp": snap.timestamp,
                "workload_tag": snap.workload_tag,
                "cpu_pct": round(snap.cpu_pct, 1),
                "cpu_per_core": [round(v, 1) for v in (snap.cpu_per_core_pct or [])],
                "cpu_temp_c": snap.cpu_package_temp_c,
                "ram_pct": round(snap.ram_pct, 1),
                "ram_used_mb": round(snap.ram_used_mb, 0),
                "ram_total_mb": round(snap.ram_total_mb, 0),
                "disk_pct": round(snap.disk_pct, 1),
                "disk_free_gb": round(snap.disk_free_gb, 1),
                "disk_total_gb": round(snap.disk_total_gb, 1),
                "bandwidth_kbps": round(snap.bandwidth_kbps, 1),
                "gpu_util_pct": snap.gpu_util_pct,
                "gpu_mem_used_mb": round(snap.gpu_mem_used_mb, 0) if snap.gpu_mem_used_mb is not None else None,
                "gpu_mem_total_mb": round(snap.gpu_mem_total_mb, 0) if snap.gpu_mem_total_mb is not None else None,
                "gpu_temp_c": snap.gpu_temp_c,
                "gpu_power_w": snap.gpu_power_w,
                "top_cpu_processes": [
                    {"pid": p.pid, "name": p.name, "cpu_pct": round(p.cpu_percent, 1)}
                    for p in snap.top_cpu_processes[:12]
                ],
                "top_gpu_processes": [
                    {
                        "pid": p.pid,
                        "name": p.name,
                        "cpu_pct": round(p.cpu_percent, 1),
                        "gpu_mb": round(p.gpu_memory_mb or 0.0, 0),
                    }
                    for p in snap.top_gpu_processes[:10]
                ],
            }

        with self._dismissed_warnings_lock:
            dismissed = set(self._dismissed_warnings)
        active_warnings = [
            w for w in self.warning_provider()
            if "LibreHardwareMonitor not running" not in w and w not in dismissed
        ]

        return {
            "server_time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "uptime_seconds": int(time.monotonic() - self.started_at_monotonic),
            "machine_id": self.machine_id,
            "elevated": self._elevated,
            "aurora_rss_mb": rss_mb,
            "aurora_rss_budget_mb": AURORA_RSS_BUDGET_MB,
            "module_b": module_b,
            "warnings": active_warnings,
            "defense": {
                "mode": dstate.mode if dstate else "OBSERVE",
                "emergency_disabled": dstate.emergency_disabled if dstate else False,
                "workload": dstate.workload if dstate else (snap.workload_tag if snap else "idle"),
                "workload_confidence": round(dstate.workload_confidence, 2) if dstate else 0.0,
                "behavioral_status": dstate.behavioral_status if dstate else "learning",
                "ml_status": dstate.ml_status if dstate else {"state": "baseline-only"},
            },
            "snapshot": snap_dict,
            "history": {
                "cpu": [round(s.cpu_pct, 1) for s in hist],
                "ram": [round(s.ram_pct, 1) for s in hist],
                "gpu": [round(s.gpu_util_pct, 1) if s.gpu_util_pct is not None else 0.0 for s in hist],
                "net": [round(s.bandwidth_kbps, 1) for s in hist],
            },
            "incidents": [
                {
                    "id": inc.id,
                    "short_id": inc.id[:8],
                    "timestamp": inc.timestamp,
                    "severity": inc.severity,
                    "confidence": round(inc.confidence, 2),
                    "status": inc.response_status,
                    "workload": inc.workload_context,
                    "sources": list(inc.sources),
                    "detection_rules": list(inc.detection_rules),
                    "duration_seconds": round(inc.duration_seconds, 1),
                    "signal_count": inc.signal_count,
                    "title": inc.title,
                    "explanation": inc.explanation,
                    "process": dict(inc.process_info),
                    "related_files": list(inc.related_files),
                    "related_network": list(inc.related_network),
                    "timeline": list(inc.timeline[-10:]),
                    "recommended_response": dict(inc.recommended_response),
                }
                for inc in incidents
            ],
            "actions": [
                {
                    "action_id": a.action_id,
                    "incident_id": a.incident_id,
                    "action_type": a.action_type,
                    "status": a.status,
                    "timestamp": a.created_at,
                    "created_at": a.created_at,
                    "executed_at": a.executed_at,
                    "reverted_at": a.reverted_at,
                    "reversible": a.action_type in ALLOWED_REVERSIBLE_ACTIONS,
                    "target": dict(a.target),
                    "justification": a.justification,
                    "result": a.error or (f"Executed at {a.executed_at}" if a.executed_at else ""),
                    "error": a.error,
                }
                for a in actions
            ],
            "alerts": [
                {
                    "id": a.id,
                    "short_id": a.id[:8],
                    "timestamp": a.timestamp,
                    "severity": a.severity.lower(),
                    "module": a.module,
                    "title": a.title,
                    "grouped_count": a.grouped_count,
                    "path": a.signals.get("path", "") if isinstance(a.signals, dict) else "",
                }
                for a in alerts
            ],
            "models": models,
            "health": {
                "collector": col_health,
                "sensors": sensors,
                "registry": reg_health,
            },
            "assistant": asst_telemetry,
            "llm_install": {
                **installer_status,
                "install_job": dict(self._llm_install_status),
            },
        }

    def _start_llm_install_job(self, body: dict[str, Any]) -> dict[str, Any]:
        # Security boundary: custom URLs, local paths, and caller-supplied hashes are
        # strictly CLI-only (`aurora-cli llm install`). The HTTP API only permits the
        # built-in pinned Aurora-4B release with hardcoded SHA-256 verification.
        forbidden_fields = ("server", "model", "model_name", "server_sha256", "model_sha256")
        supplied = [k for k in forbidden_fields if str(body.get(k, "")).strip()]
        if supplied:
            raise ValueError(
                f"Custom LLM parameters ({', '.join(supplied)}) are disabled on the HTTP API; "
                "use CLI: aurora-cli llm install"
            )
        server_src = DEFAULT_SERVER_URL
        model_src = DEFAULT_MODEL_URL
        model_name = DEFAULT_MODEL_NAME
        server_sha = DEFAULT_SERVER_SHA256
        model_sha = DEFAULT_MODEL_SHA256

        with self._llm_install_lock:
            if self._llm_install_status.get("running"):
                return {"started": False, "message": "An installation is already in progress."}
            self._llm_install_status = {"running": True, "message": "Starting installation...", "error": None}

        def _worker() -> None:
            try:
                installer = LLMInstaller(self.llm_dir)

                def _progress(msg: str) -> None:
                    with self._llm_install_lock:
                        self._llm_install_status["message"] = msg

                manifest = installer.install(
                    server_source=server_src,
                    model_source=model_src,
                    model_filename=model_name,
                    expected_server_sha256=server_sha,
                    expected_model_sha256=model_sha,
                    progress=_progress,
                )
                with self._llm_status_lock:
                    self._llm_manifest_sig = None
                    self._llm_status_cache = None
                with self._llm_install_lock:
                    self._llm_install_status = {
                        "running": False,
                        "message": f"Installed & SHA-256 verified {manifest['model_file']}.",
                        "error": None,
                    }
            except (OSError, ValueError, LLMIntegrityError) as exc:
                with self._llm_install_lock:
                    self._llm_install_status = {
                        "running": False,
                        "message": "Install failed.",
                        "error": str(exc),
                    }

        threading.Thread(target=_worker, name="aurora-llm-install", daemon=True).start()
        return {"started": True, "message": "Installation started in background."}

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        ipc = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                LOGGER.debug("IPC %s", format % args)

            def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict[str, Any]:
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0:
                    return {}
                raw = self.rfile.read(min(length, 1_048_576))
                parsed = json.loads(raw.decode("utf-8"))
                return parsed if isinstance(parsed, dict) else {}

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                path = parsed.path

                if path in ("/", "/index.html"):
                    html_file = _static_index_path()
                    if not html_file.exists():
                        self._send_json({"error": "GUI assets missing"}, status=404)
                        return
                    data = html_file.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path in ("/assets/logo.png", "/favicon.ico"):
                    logo_file = _static_logo_path()
                    if not logo_file.exists():
                        self._send_json({"error": "Logo missing"}, status=404)
                        return
                    data = logo_file.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Cache-Control", "public, max-age=86400")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if not ipc._is_authorized(self.headers, query):
                    self._send_json({"error": "Unauthorized"}, status=401)
                    return

                if path == "/api/health":
                    self._send_json({"ok": True, "pid": os.getpid(), "elevated": ipc._elevated})
                    return

                if path == "/api/state":
                    self._send_json(ipc.build_state_payload())
                    return

                if path == "/api/stream":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while not ipc._stop_event.is_set():
                            payload = json.dumps(ipc.build_state_payload(), ensure_ascii=False)
                            chunk = f"event: state\ndata: {payload}\n\n".encode("utf-8")
                            self.wfile.write(chunk)
                            self.wfile.flush()
                            if ipc._stop_event.wait(1.0):
                                break
                    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                        return
                    return

                self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlsplit(self.path)
                query = urllib.parse.parse_qs(parsed.query)
                if not ipc._is_authorized(self.headers, query):
                    self._send_json({"error": "Unauthorized"}, status=401)
                    return

                try:
                    body = self._read_json_body()
                except ValueError:
                    self._send_json({"error": "Invalid JSON body"}, status=400)
                    return

                path = parsed.path
                try:
                    if path == "/api/mode":
                        if ipc.defense_engine is None:
                            self._send_json({"error": "DefenseEngine not active"}, status=503)
                            return
                        new_mode = ipc.defense_engine.response.set_mode(str(body.get("mode", "")), actor="gui")
                        self._send_json({"ok": True, "mode": new_mode})
                        return

                    if path == "/api/panic":
                        if ipc.defense_engine is None:
                            self._send_json({"error": "DefenseEngine not active"}, status=503)
                            return
                        cancelled = ipc.defense_engine.response.emergency_disable(
                            actor="gui", revert_active=bool(body.get("revert_active", False))
                        )
                        self._send_json({"ok": True, "cancelled": cancelled, "mode": "OBSERVE"})
                        return

                    if path == "/api/unpanic":
                        if ipc.defense_engine is None:
                            self._send_json({"error": "DefenseEngine not active"}, status=503)
                            return
                        ipc.defense_engine.response.reset_emergency_disable(actor="gui")
                        self._send_json({"ok": True})
                        return

                    if path == "/api/tag":
                        tag = str(body.get("tag", "")).strip().lower()
                        if not set_workload_tag(tag):
                            self._send_json({"error": f"Invalid workload tag: {tag!r}"}, status=400)
                            return
                        if ipc.defense_engine is not None:
                            ipc.defense_engine.workload_engine.set_manual_override(tag)
                        self._send_json({"ok": True, "tag": tag})
                        return

                    if path in ("/api/actions/approve", "/api/actions/reject", "/api/actions/undo"):
                        if ipc.defense_engine is None:
                            self._send_json({"error": "DefenseEngine not active"}, status=503)
                            return
                        aid = str(body.get("action_id", "")).strip()
                        if not aid:
                            self._send_json({"error": "Missing action_id"}, status=400)
                            return
                        resp = ipc.defense_engine.response
                        if path.endswith("/approve"):
                            rec = resp.approve_action(aid, actor="gui")
                        elif path.endswith("/reject"):
                            rec = resp.reject_action(aid, actor="gui")
                        else:
                            rec = resp.undo_action(aid, actor="gui")
                        self._send_json({"ok": True, "action_id": rec.action_id, "status": rec.status, "result": rec.result})
                        return

                    if path in ("/api/incidents/dismiss", "/api/incidents/normal"):
                        if ipc.defense_engine is None:
                            self._send_json({"error": "DefenseEngine not active"}, status=503)
                            return
                        new_status = "marked_normal" if path.endswith("/normal") else "dismissed"
                        if bool(body.get("all", False)):
                            open_incs = ipc.defense_engine.incidents.get_incidents(limit=200, include_closed=False)
                            count = sum(
                                1
                                for i in open_incs
                                if ipc.defense_engine.incidents.update_response_status(i.id, new_status)
                            )
                            self._send_json({"ok": True, "updated": count, "status": new_status})
                            return
                        inc_id = str(body.get("incident_id", "")).strip()
                        if not inc_id:
                            self._send_json({"error": "Missing incident_id"}, status=400)
                            return
                        ok = ipc.defense_engine.incidents.update_response_status(inc_id, new_status)
                        self._send_json({"ok": bool(ok), "incident_id": inc_id, "status": new_status})
                        return

                    if path in ("/api/alerts/dismiss", "/api/alerts/normal"):
                        if path.endswith("/dismiss") and bool(body.get("all", False)):
                            open_alerts = ipc.storage.get_alerts(limit=500, include_dismissed=False)
                            count = sum(1 for a in open_alerts if ipc.storage.dismiss_alert(a.id))
                            self._send_json({"ok": True, "updated": count})
                            return
                        alert_id = str(body.get("alert_id", "")).strip()
                        if not alert_id:
                            self._send_json({"error": "Missing alert_id"}, status=400)
                            return
                        if path.endswith("/dismiss"):
                            ok = ipc.storage.dismiss_alert(alert_id)
                        else:
                            ok = ipc.storage.mark_alert_normal(alert_id)
                        self._send_json({"ok": bool(ok)})
                        return

                    if path == "/api/assistant/open":
                        svc = ipc._get_assistant()
                        dec = svc.open_session()
                        self._send_json({
                            "ok": True,
                            "allowed": dec.allowed,
                            "backend": dec.backend,
                            "reason": dec.reason,
                            "worker": svc.worker_telemetry().to_dict(),
                        })
                        return

                    if path == "/api/assistant/ask":
                        question = str(body.get("question", "")).strip()
                        if not question:
                            self._send_json({"error": "Empty question"}, status=400)
                            return
                        svc = ipc._get_assistant()
                        reply = svc.ask(question)
                        self._send_json({
                            "ok": True,
                            "text": reply.text,
                            "backend": reply.backend,
                            "latency_ms": reply.latency_ms,
                            "governor_reason": reply.governor_reason,
                            "proposals": [p.to_dict() for p in reply.proposals],
                            "worker": svc.worker_telemetry().to_dict(),
                        })
                        return

                    if path == "/api/warnings/dismiss":
                        msg = str(body.get("message", "")).strip()
                        with ipc._dismissed_warnings_lock:
                            if bool(body.get("all", False)) or not msg:
                                for w in ipc.warning_provider():
                                    ipc._dismissed_warnings.add(w)
                            else:
                                ipc._dismissed_warnings.add(msg)
                        self._send_json({"ok": True})
                        return

                    if path == "/api/assistant/clear":
                        with ipc._assistant_lock:
                            asst = ipc._assistant
                        if asst is not None:
                            asst.clear_history()
                        self._send_json({"ok": True})
                        return

                    if path == "/api/assistant/close":
                        with ipc._assistant_lock:
                            asst = ipc._assistant
                        unloaded = asst.close_session() if asst is not None else False
                        worker_info = (
                            asst.worker_telemetry().to_dict()
                            if asst is not None
                            else {
                                "running": False,
                                "state": "unloaded",
                                "pid": None,
                                "host_rss_mb": 0.0,
                                "vram_used_mb": 0.0,
                                "vram_free_mb": get_gpu_vram_free_mb(),
                                "model_name": None,
                                "reason": "released",
                            }
                        )
                        self._send_json({"ok": True, "unloaded": unloaded, "worker": worker_info})
                        return

                    if path == "/api/llm/install":
                        res = ipc._start_llm_install_job(body)
                        self._send_json({"ok": True, **res})
                        return

                    if path == "/api/shutdown":
                        self._send_json({"ok": True, "message": "Shutdown requested"})
                        if ipc.on_shutdown is not None:
                            threading.Thread(target=ipc.on_shutdown, daemon=True).start()
                        return

                    self._send_json({"error": "Not found"}, status=404)
                except (KeyError, ValueError, PermissionError, RuntimeError, OSError) as exc:
                    self._send_json({"error": str(exc)}, status=400)

        return Handler

    def start(self) -> IPCConnectionInfo:
        """Start the loopback HTTP+SSE server on a background daemon thread."""
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        httpd.daemon_threads = True
        port = int(httpd.server_address[1])
        self._httpd = httpd
        self.info = IPCConnectionInfo(
            port=port,
            token=self.token,
            pid=os.getpid(),
            started_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            elevated=self._elevated,
        )
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.info.to_dict(), indent=2), encoding="utf-8")
        if os.name != "nt":
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
        os.replace(tmp, self.state_path)

        self._thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.25}, name="aurora-ipc", daemon=True)
        self._thread.start()
        LOGGER.info("Aurora local IPC listening on 127.0.0.1:%d", port)
        return self.info

    def stop(self) -> None:
        """Stop the IPC server, unload any GPU worker, and remove ipc_state.json."""
        self._stop_event.set()
        with self._assistant_lock:
            asst = self._assistant
        if asst is not None:
            try:
                asst.close_session()
            except Exception as exc:
                LOGGER.debug("Error closing assistant during IPC shutdown: %s", exc)
        if self._httpd is not None:
            try:
                self._httpd.shutdown()
                self._httpd.server_close()
            except Exception as exc:
                LOGGER.debug("Error closing IPC server: %s", exc)
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            if self.state_path.exists():
                cur = IPCConnectionInfo.load(self.state_path)
                if cur is None or cur.pid == os.getpid():
                    self.state_path.unlink(missing_ok=True)
        except OSError:
            pass


class AuroraIPCClient:
    """Thin fast CLI client for a running Aurora engine (127.0.0.1 loopback only)."""

    def __init__(self, info: IPCConnectionInfo) -> None:
        self.info = info

    @classmethod
    def discover(cls, state_path: str | Path = IPC_STATE_PATH, *, timeout: float = 0.8) -> Optional["AuroraIPCClient"]:
        info = IPCConnectionInfo.load(state_path)
        if info is None:
            return None
        client = cls(info)
        try:
            res = client.get("/api/health", timeout=timeout)
            return client if res.get("ok") else None
        except Exception:
            return None

    def get(self, endpoint: str, *, timeout: float = 3.0) -> dict[str, Any]:
        url = f"{self.info.base_url}{endpoint}"
        if not url.startswith("http://127.0.0.1:"):
            raise ValueError(f"Refusing non-loopback IPC URL: {url}")
        req = urllib.request.Request(  # noqa: S310 - 127.0.0.1 loopback only
            url,
            headers={"Authorization": f"Bearer {self.info.token}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 127.0.0.1 loopback only
            return dict(json.loads(resp.read().decode("utf-8")))

    def post(self, endpoint: str, payload: Optional[dict[str, Any]] = None, *, timeout: float = 15.0) -> dict[str, Any]:
        url = f"{self.info.base_url}{endpoint}"
        if not url.startswith("http://127.0.0.1:"):
            raise ValueError(f"Refusing non-loopback IPC URL: {url}")
        data = json.dumps(payload or {}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - 127.0.0.1 loopback only
            url,
            data=data,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.info.token}",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 - 127.0.0.1 loopback only
                return dict(json.loads(resp.read().decode("utf-8")))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            try:
                err_obj = json.loads(detail)
                raise RuntimeError(str(err_obj.get("error", detail))) from exc
            except ValueError as vexc:
                raise RuntimeError(detail or str(exc)) from vexc
