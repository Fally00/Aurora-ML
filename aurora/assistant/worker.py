"""GPU-only managed llama-server child worker with Win32 Job Object and true 0 MB unload."""

from __future__ import annotations

import ctypes
import json
import logging
import os
import re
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
from Data.eventlog_monitor import _is_elevated
from aurora.assistant.installer import LLMInstaller, LLMIntegrityError
from aurora.assistant.policy import AssistantGovernor, AssistantPolicy, GovernorDecision
from aurora.health import HealthTracker, get_health_registry

LOGGER = logging.getLogger(__name__)
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_ORPHAN_THINK_RE = re.compile(r"</?think>\s*", re.IGNORECASE)
_TRUSTED_ELEVATED_PRINCIPALS = frozenset({
    "nt authority\\system",
    "builtin\\administrators",
    "nt service\\trustedinstaller",
    "creator owner",
})
_WRITE_ACL_TOKENS = ("(f)", "(m)", "(w)", "(wd)", "(ad)", "(wa)", "(dc)")


def is_dir_safe_for_elevated_exec(directory: os.PathLike[str] | str) -> tuple[bool, str]:
    """Fail-closed Windows DACL check preventing Admin DLL-hijack from user-writable dirs.

    Returns ``(True, "")`` when non-Windows or when only SYSTEM/Administrators/TrustedInstaller
    hold write/modify/full-control permissions on ``directory``.
    """
    if os.name != "nt":
        return True, ""
    target = str(directory)
    try:
        proc = subprocess.run(
            ["icacls", target],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"could not inspect ACLs on {target}: {exc}"
    if proc.returncode != 0:
        return False, f"icacls failed (exit {proc.returncode}) on {target}"

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    parsed_any = False
    for line in lines:
        lower = line.lower()
        if lower.startswith("successfully processed") or lower.startswith("failed processing"):
            continue
        # Strip leading directory path on the first ACE line.
        if lower.startswith(target.lower()):
            ace = line[len(target):].strip()
        else:
            ace = line
        if not ace or ":" not in ace:
            continue
        parsed_any = True
        principal, perms = ace.split(":", 1)
        principal_l = principal.strip().lower()
        perms_l = perms.strip().lower()
        # Strip inheritance flags like (OI)(CI)(I) and inspect effective rights.
        has_write = any(tok in perms_l for tok in _WRITE_ACL_TOKENS)
        if has_write and principal_l not in _TRUSTED_ELEVATED_PRINCIPALS:
            return (
                False,
                f"directory {target} grants write access to non-admin principal {principal.strip()!r}",
            )
    if not parsed_any:
        return False, f"no parseable ACL entries returned for {target}"
    return True, ""


class LLMContextOverflowError(RuntimeError):
    """Raised when llama-server rejects a prompt for exceeding its n_ctx window."""


def _clean_llm_reply(text: str) -> str:
    """Strip Qwen3 reasoning tags or stray leading chat-template artifacts."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _ORPHAN_THINK_RE.sub("", cleaned).strip()
    if cleaned.startswith("%\n"):
        cleaned = cleaned[2:].lstrip()
    elif cleaned == "%":
        cleaned = ""
    return cleaned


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
    vram_used_mb: float = 0.0
    vram_free_mb: Optional[float] = None
    model_name: Optional[str] = None
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "running": self.running,
            "state": self.state,
            "pid": self.pid,
            "host_rss_mb": round(self.host_rss_mb, 1),
            "vram_used_mb": round(self.vram_used_mb, 0),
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
        startup_timeout_seconds: float = 30.0,
    ) -> None:
        self.policy = policy or AssistantPolicy()
        self.governor = AssistantGovernor(self.policy)
        self.installer = installer or LLMInstaller()
        self._vram_free_provider = vram_free_provider
        self._popen_factory = popen_factory
        self._health_probe = health_probe or self._default_health_probe
        self._startup_timeout = startup_timeout_seconds

        self._lock = threading.Lock()
        self._lifecycle_lock = threading.Lock()
        self._cancel_load = threading.Event()
        self._proc: Any = None
        self._job: Optional[_Win32JobObject] = None
        self._port: Optional[int] = None
        self._api_key: str = ""
        self._model_name: Optional[str] = None
        self._state: str = "unloaded"
        self._last_reason: str = "standby"
        self._last_activity: float = 0.0
        self._pre_load_vram_free_mb: Optional[float] = None
        self._verified_manifest_sig: Optional[tuple[int, int]] = None
        self._verified_manifest: Optional[dict[str, Any]] = None
        self._health = HealthTracker("llm_worker")
        self._health.mark_stopped(reason="standby (0 MB VRAM)")
        get_health_registry().register(self._health)

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _manifest_sig(self) -> Optional[tuple[int, int]]:
        try:
            st = self.installer.manifest_path.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def _get_verified_manifest(self) -> dict[str, Any]:
        """Verify SHA-256 once per manifest version so ask() never re-hashes 2.4 GB per turn."""
        sig = self._manifest_sig()
        if sig is not None and self._verified_manifest is not None and self._verified_manifest_sig == sig:
            # Quick existence check (<0.1 ms) alongside cached SHA-256 verification.
            model_path = self.installer.llm_dir / str(self._verified_manifest["model_file"])
            bin_path = self.installer.llm_dir / str(self._verified_manifest["binary_file"])
            if model_path.exists() and bin_path.exists():
                return self._verified_manifest
        manifest = self.installer.verify()
        self._verified_manifest_sig = sig
        self._verified_manifest = manifest
        return manifest

    def telemetry(self) -> WorkerTelemetry:
        free_vram = self._vram_free_provider()
        with self._lock:
            proc = self._proc
            running = proc is not None and proc.poll() is None
            pid = int(proc.pid) if running and getattr(proc, "pid", None) else None
            state = self._state if (running or self._state == "starting") else ("unloaded" if self._state == "ready" else self._state)
            model = self._model_name if (running or self._state == "starting") else None
            reason = self._last_reason
            pre_free = self._pre_load_vram_free_mb if running else None

        rss_mb = 0.0
        if pid is not None:
            try:
                rss_mb = psutil.Process(pid).memory_info().rss / (1024 ** 2)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                rss_mb = 0.0

        vram_used_mb = 0.0
        if running and pre_free is not None and free_vram is not None:
            vram_used_mb = max(0.0, pre_free - free_vram)

        return WorkerTelemetry(
            running=running,
            state=state,
            pid=pid,
            host_rss_mb=rss_mb,
            vram_used_mb=vram_used_mb,
            vram_free_mb=free_vram,
            model_name=model,
            reason=reason,
        )

    def ensure_loaded(self, *, workload: str) -> GovernorDecision:
        """Check hardware/workload barriers and spawn at most one GPU-only worker."""
        with self._lifecycle_lock:
            self._cancel_load.clear()
            free_vram = self._vram_free_provider()
            already_running = self.is_running

            if already_running:
                decision = self.governor.evaluate(
                    workload=workload,
                    free_vram_mb=free_vram,
                    worker_installed=True,
                    worker_already_running=True,
                )
                if not decision.allowed:
                    self._unload_locked(reason=decision.reason)
                    with self._lock:
                        self._state = "blocked"
                        self._last_reason = decision.reason
                    return decision
                with self._lock:
                    self._last_activity = time.monotonic()
                return decision

            # Fast pre-check before touching SHA-256 so blocked workloads / missing files bail in <1 ms.
            quick_status = self.installer.status(verify_hashes=False)
            decision = self.governor.evaluate(
                workload=workload,
                free_vram_mb=free_vram,
                worker_installed=quick_status.installed and (quick_status.error in (None, "Verifying SHA-256 integrity...")),
                worker_already_running=False,
            )
            if not decision.allowed:
                with self._lock:
                    self._state = "blocked"
                    self._last_reason = decision.reason
                return decision

            # Security boundary: when Aurora runs as Administrator, refuse to spawn an
            # external binary/DLLs from a directory writable by non-admin users (prevents
            # local DLL-hijack privilege escalation).
            if _is_elevated():
                acl_ok, acl_reason = is_dir_safe_for_elevated_exec(self.installer.llm_dir)
                if not acl_ok:
                    msg = (
                        "Refused to run LLM worker as Administrator from user-writable folder "
                        f"({acl_reason}); run Aurora unelevated or lock down ACLs."
                    )
                    LOGGER.warning(msg)
                    self._health.record_degraded(msg, recoverable=False)
                    with self._lock:
                        self._state = "blocked"
                        self._last_reason = msg
                    return GovernorDecision(False, "grounded", msg, free_vram)

            # Verify SHA-256 once per manifest before spawning binary & weights.
            try:
                manifest = self._get_verified_manifest()
            except LLMIntegrityError as exc:
                msg = f"Refused to start LLM worker: {exc}"
                LOGGER.warning(msg)
                self._health.record_error(exc, recoverable=False)
                with self._lock:
                    self._state = "error"
                    self._last_reason = msg
                return GovernorDecision(False, "grounded", msg, free_vram)

            if self._cancel_load.is_set():
                return GovernorDecision(False, "grounded", "Load cancelled by user.", free_vram)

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
                "--n-gpu-layers", "999",
                "--ctx-size", str(self.policy.max_context_tokens),
                "--parallel", "1",
                "--flash-attn", "on",
                "--cache-type-k", "q8_0",
                "--cache-type-v", "q8_0",
                "--batch-size", "512",
                "--no-warmup",
                "--reasoning", "off",
                "--no-webui",
            ]

            with self._lock:
                self._state = "starting"
                self._model_name = str(manifest["model_file"])
                self._pre_load_vram_free_mb = free_vram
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
                    self._model_name = None
                    self._pre_load_vram_free_mb = None
                    self._last_reason = msg
                return GovernorDecision(False, "grounded", msg, free_vram)

            # Track immediately so unload() or telemetry() always sees the active child process.
            with self._lock:
                self._proc = proc
                self._job = job
                self._port = port
                self._api_key = api_key

            base_url = f"http://127.0.0.1:{port}"
            deadline = time.monotonic() + self._startup_timeout
            ready = False
            while time.monotonic() < deadline:
                if self._cancel_load.is_set() or proc.poll() is not None:
                    break
                if self._health_probe(base_url, api_key):
                    ready = True
                    break
                time.sleep(0.15)

            if not ready or self._cancel_load.is_set():
                self._unload_locked(reason="cancelled" if self._cancel_load.is_set() else "startup_failed")
                msg = (
                    "GPU load cancelled."
                    if self._cancel_load.is_set()
                    else "LLM worker exited or timed out before becoming ready on GPU."
                )
                if not self._cancel_load.is_set():
                    self._health.record_error(msg, recoverable=True)
                    with self._lock:
                        self._state = "error"
                        self._last_reason = msg
                return GovernorDecision(False, "grounded", msg, self._vram_free_provider())

            with self._lock:
                self._state = "ready"
                self._last_reason = "loaded in VRAM"
                self._last_activity = time.monotonic()

            self._health.record_success(model=manifest["model_file"], pid=getattr(proc, "pid", None))
            return decision

    def _unload_locked(self, *, reason: str = "closed") -> bool:
        """Internal teardown called while holding _lifecycle_lock."""
        with self._lock:
            proc = self._proc
            job = self._job
            self._proc = None
            self._job = None
            self._port = None
            self._api_key = ""
            self._model_name = None
            self._pre_load_vram_free_mb = None
            self._state = "unloaded"
            self._last_reason = reason

        had_proc = proc is not None
        if proc is not None:
            self._terminate_process(proc, job)
        elif job is not None:
            job.close()

        # Also clean up any stray child llama-server processes belonging to this Aurora process.
        killed_stray = self._cleanup_child_llama_processes()
        self._health.mark_stopped(reason=reason)
        if had_proc or killed_stray:
            LOGGER.info("Unloaded LLM worker (%s); VRAM reclaimed", reason)
        return had_proc or killed_stray

    def unload(self, *, reason: str = "closed") -> bool:
        """Terminate the child worker so Windows + GPU reclaim 100% of VRAM & RAM."""
        self._cancel_load.set()
        with self._lifecycle_lock:
            return self._unload_locked(reason=reason)

    @staticmethod
    def _cleanup_child_llama_processes() -> bool:
        killed = False
        try:
            me = psutil.Process(os.getpid())
            for child in me.children(recursive=True):
                try:
                    if "llama-server" in (child.name() or "").lower():
                        child.terminate()
                        try:
                            child.wait(timeout=2.0)
                        except psutil.TimeoutExpired:
                            child.kill()
                            child.wait(timeout=1.0)
                        killed = True
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError):
            pass
        return killed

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
        timeout_seconds: float = 60.0,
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
                "temperature": 0.4,
                "chat_template_kwargs": {"enable_thinking": False},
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
        try:
            with urllib.request.urlopen(req, timeout=timeout_seconds) as resp:  # noqa: S310 - 127.0.0.1 loopback only
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw_err = ""
            try:
                raw_err = exc.read().decode("utf-8", errors="replace").strip()
            except Exception:
                raw_err = ""
            err_type = ""
            err_msg = raw_err[:320] or str(exc)
            try:
                parsed = json.loads(raw_err)
                err_obj = parsed.get("error") if isinstance(parsed, dict) else None
                if isinstance(err_obj, dict):
                    err_type = str(err_obj.get("type") or "")
                    err_msg = str(err_obj.get("message") or err_msg)
            except ValueError:
                pass
            if exc.code == 400 and (
                err_type == "exceed_context_size_error"
                or "exceeds the available context size" in err_msg.lower()
            ):
                raise LLMContextOverflowError(err_msg) from exc
            raise RuntimeError(f"HTTP {exc.code}: {err_msg}") from exc
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError("Empty completion from local LLM worker")
        content = _clean_llm_reply(str(choices[0].get("message", {}).get("content", "")))
        with self._lock:
            self._last_activity = time.monotonic()
        return content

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
