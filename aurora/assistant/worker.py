"""GPU-only managed llama-server child worker with Win32 Job Object and true 0 MB unload."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import secrets
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Optional

import psutil

from Data.collector_v2 import get_gpu_vram_free_mb
from aurora.assistant.installer import LLMInstaller, LLMIntegrityError
from aurora.assistant.policy import AssistantGovernor, AssistantPolicy, GovernorDecision
from aurora.health import HealthTracker, get_health_registry

LOGGER = logging.getLogger(__name__)


class _Win32JobObject:
    """Attaches a child process to a Win32 Job Object with KILL_ON_JOB_CLOSE.

    Guarantees zero zombie LLM processes if Aurora.exe terminates unexpectedly.
    No-op on non-Windows platforms.
    """

    def __init__(self) -> None:
        self._handle: Optional[int] = None

    def attach(self, pid: int) -> bool:
        if os.name != "nt":
            return False
        try:
            kernel32 = ctypes.windll.kernel32
            job = kernel32.CreateJobObjectW(None, None)
            if not job:
                return False

            # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (class 9) with KILL_ON_JOB_CLOSE (0x2000).
            class _IO_COUNTERS(ctypes.Structure):
                _fields_ = [(f"c{i}", ctypes.c_uint64) for i in range(6)]

            class _BASIC_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", ctypes.c_uint32),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", ctypes.c_uint32),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", ctypes.c_uint32),
                    ("SchedulingClass", ctypes.c_uint32),
                ]

            class _EXTENDED_LIMIT(ctypes.Structure):
                _fields_ = [
                    ("BasicLimitInformation", _BASIC_LIMIT),
                    ("IoInfo", _IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t),
                ]

            info = _EXTENDED_LIMIT()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ok = kernel32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info))
            if not ok:
                kernel32.CloseHandle(job)
                return False

            PROCESS_SET_QUOTA = 0x0100
            PROCESS_TERMINATE = 0x0001
            proc_handle = kernel32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, int(pid))
            if not proc_handle:
                kernel32.CloseHandle(job)
                return False
            try:
                assigned = bool(kernel32.AssignProcessToJobObject(job, proc_handle))
            finally:
                kernel32.CloseHandle(proc_handle)

            if not assigned:
                kernel32.CloseHandle(job)
                return False
            self._handle = int(job)
            return True
        except Exception as exc:
            LOGGER.debug("Win32 Job Object attachment skipped: %s", exc)
            return False

    def close(self) -> None:
        if os.name == "nt" and self._handle:
            try:
                ctypes.windll.kernel32.CloseHandle(self._handle)
            except Exception:
                pass
            self._handle = None


def _pick_free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class WorkerTelemetry:
    """Separate host RAM and VRAM accounting for the child LLM worker."""

    running: bool
    state: str  # unloaded | starting | ready | blocked | error
    pid: Optional[int] = None
    host_rss_mb: float = 0.0
    vram_free_mb: Optional[float] = None
    model_name: Optional[str] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "state": self.state,
            "pid": self.pid,
            "host_rss_mb": round(self.host_rss_mb, 1),
            "vram_free_mb": round(self.vram_free_mb, 0) if self.vram_free_mb is not None else None,
            "model_name": self.model_name,
            "reason": self.reason,
        }


class LlamaWorkerManager:
    """Owns the on-demand GPU-only llama-server.exe child process lifecycle."""

    def __init__(
        self,
        *,
        policy: Optional[AssistantPolicy] = None,
        installer: Optional[LLMInstaller] = None,
        vram_free_provider: Callable[[], Optional[float]] = get_gpu_vram_free_mb,
        popen_factory: Callable[..., Any] = subprocess.Popen,
        health_probe: Optional[Callable[[str, str], bool]] = None,
        startup_timeout_seconds: float = 25.0,
    ) -> None:
        self.policy = policy or AssistantPolicy()
        self.governor = AssistantGovernor(self.policy)
        self.installer = installer or LLMInstaller()
        self._vram_free_provider = vram_free_provider
        self._popen_factory = popen_factory
        self._health_probe = health_probe or self._default_health_probe
        self._startup_timeout = startup_timeout_seconds

        self._lock = threading.Lock()
        self._proc: Any = None
        self._job: Optional[_Win32JobObject] = None
        self._port: Optional[int] = None
        self._api_key: str = ""
        self._model_name: Optional[str] = None
        self._state: str = "unloaded"
        self._last_reason: str = "idle"
        self._last_activity: float = 0.0
        self._health = HealthTracker("llm_worker")
        self._health.mark_stopped(reason="standby (0 MB VRAM)")
        get_health_registry().register(self._health)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def telemetry(self) -> WorkerTelemetry:
        free_vram = self._vram_free_provider()
        with self._lock:
            proc = self._proc
            running = proc is not None and proc.poll() is None
            pid = int(proc.pid) if running and getattr(proc, "pid", None) else None
            state = self._state if running else ("unloaded" if self._state == "ready" else self._state)
            model = self._model_name if running else None
            reason = self._last_reason

        rss_mb = 0.0
        if pid is not None:
            try:
                rss_mb = psutil.Process(pid).memory_info().rss / (1024 ** 2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                rss_mb = 0.0

        return WorkerTelemetry(
            running=running,
            state=state,
            pid=pid,
            host_rss_mb=rss_mb,
            vram_free_mb=free_vram,
            model_name=model,
            reason=reason,
        )

    def ensure_loaded(self, *, workload: str) -> GovernorDecision:
        """Check hardware/workload barriers and spawn the GPU-only worker if allowed."""
        free_vram = self._vram_free_provider()
        install_status = self.installer.status()
        already_running = self.is_running

        decision = self.governor.evaluate(
            workload=workload,
            free_vram_mb=free_vram,
            worker_installed=install_status.installed and install_status.verified,
            worker_already_running=already_running,
        )
        if not decision.allowed:
            if already_running:
                self.unload(reason=decision.reason)
            with self._lock:
                self._state = "blocked"
                self._last_reason = decision.reason
            return decision

        if already_running:
            with self._lock:
                self._last_activity = time.monotonic()
            return decision

        # Re-verify SHA-256 right before spawning binary & weights.
        try:
            manifest = self.installer.verify()
        except LLMIntegrityError as exc:
            msg = f"Refused to start LLM worker: {exc}"
            LOGGER.warning(msg)
            self._health.record_error(exc, recoverable=False)
            with self._lock:
                self._state = "error"
                self._last_reason = msg
            return GovernorDecision(False, "grounded", msg, free_vram)

        bin_path = str(self.installer.llm_dir / manifest["binary_file"])
        model_path = str(self.installer.llm_dir / manifest["model_file"])
        port = _pick_free_loopback_port()
        api_key = secrets.token_hex(24)

        cmd = [
            bin_path,
            "--model", model_path,
            "--host", "127.0.0.1",
            "--port", str(port),
            "--api-key", api_key,
            "--n-gpu-layers", "999",  # GPU-only: offload all layers to dedicated VRAM
            "--ctx-size", str(self.policy.max_context_tokens),
            "--no-webui",
        ]

        with self._lock:
            self._state = "starting"
            self._last_reason = "loading model into VRAM"
            self._health.mark_starting(model=manifest["model_file"], port=port)

        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
            proc = self._popen_factory(
                cmd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            job = _Win32JobObject()
            if getattr(proc, "pid", None):
                job.attach(int(proc.pid))
        except OSError as exc:
            msg = f"Failed to spawn llama-server: {exc}"
            LOGGER.warning(msg)
            self._health.record_error(exc, recoverable=True)
            with self._lock:
                self._state = "error"
                self._last_reason = msg
            return GovernorDecision(False, "grounded", msg, free_vram)

        base_url = f"http://127.0.0.1:{port}"
        deadline = time.monotonic() + self._startup_timeout
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                break
            if self._health_probe(base_url, api_key):
                ready = True
                break
            time.sleep(0.2)

        if not ready:
            self._terminate_process(proc, job)
            msg = "LLM worker exited or timed out before becoming ready on GPU."
            self._health.record_error(msg, recoverable=True)
            with self._lock:
                self._state = "error"
                self._last_reason = msg
            return GovernorDecision(False, "grounded", msg, free_vram)

        with self._lock:
            self._proc = proc
            self._job = job
            self._port = port
            self._api_key = api_key
            self._model_name = str(manifest["model_file"])
            self._state = "ready"
            self._last_reason = "loaded in VRAM"
            self._last_activity = time.monotonic()

        self._health.record_success(model=manifest["model_file"], pid=getattr(proc, "pid", None))
        return decision

    def unload(self, *, reason: str = "closed") -> bool:
        """Terminate the child worker so Windows + CUDA reclaim 100% of VRAM & RAM."""
        with self._lock:
            proc = self._proc
            job = self._job
            self._proc = None
            self._job = None
            self._port = None
            self._api_key = ""
            self._model_name = None
            self._state = "unloaded"
            self._last_reason = reason

        if proc is None:
            return False

        self._terminate_process(proc, job)
        self._health.mark_stopped(reason=reason)
        LOGGER.info("Unloaded LLM worker (%s); VRAM reclaimed", reason)
        return True

    def handle_workload_change(self, new_workload: str) -> bool:
        """Immediately force-unload if the host enters a blocked workload (e.g. gaming)."""
        if (new_workload or "").strip().lower() in self.policy.blocked_workloads and self.is_running:
            return self.unload(reason=f"blocked_workload:{new_workload}")
        return False

    def check_idle_timeout(self, *, now_monotonic: Optional[float] = None) -> bool:
        """Auto-unload if the assistant has been idle beyond policy.idle_unload_seconds."""
        timeout = self.policy.idle_unload_seconds
        if timeout <= 0 or not self.is_running:
            return False
        now = time.monotonic() if now_monotonic is None else now_monotonic
        with self._lock:
            idle_for = now - self._last_activity
        if idle_for >= timeout:
            return self.unload(reason=f"idle_timeout:{timeout}s")
        return False

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        max_tokens: Optional[int] = None,
        timeout_seconds: float = 45.0,
    ) -> str:
        """Send a chat completion request to the local loopback llama-server."""
        with self._lock:
            if self._proc is None or self._proc.poll() is not None or self._port is None:
                raise RuntimeError("LLM worker is not running")
            url = f"http://127.0.0.1:{self._port}/v1/chat/completions"
            token = self._api_key
            self._last_activity = time.monotonic()

        payload = json.dumps(
            {
                "messages": messages,
                "max_tokens": max_tokens or self.policy.max_response_tokens,
                "temperature": 0.2,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(  # noqa: S310 - 127.0.0.1 loopback only
            url,
            data=payload,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:  # noqa: S310 - 127.0.0.1 loopback only
            body = json.loads(resp.read().decode("utf-8"))
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("Empty completion from local LLM worker")
        content = choices[0].get("message", {}).get("content", "")
        with self._lock:
            self._last_activity = time.monotonic()
        return str(content).strip()

    @staticmethod
    def _default_health_probe(base_url: str, api_key: str) -> bool:
        req = urllib.request.Request(  # noqa: S310 - 127.0.0.1 loopback only
            f"{base_url}/health",
            headers={"Authorization": f"Bearer {api_key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=1.5) as resp:  # noqa: S310 - 127.0.0.1 loopback only
                return int(getattr(resp, "status", 0)) == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    @staticmethod
    def _terminate_process(proc: Any, job: Optional[_Win32JobObject]) -> None:
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception as exc:
            LOGGER.debug("Error terminating LLM worker: %s", exc)
        finally:
            if job is not None:
                job.close()
