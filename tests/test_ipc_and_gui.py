"""Tests for Aurora loopback IPC server/client, ring buffer, GUI assets, icon gen, and slim CLI."""

from __future__ import annotations

import subprocess
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.assistant.installer import LLMInstaller
from aurora.assistant.service import AssistantService
from aurora.assistant.worker import LlamaWorkerManager
from aurora.engine import DefenseEngine
from aurora.gui.desktop import open_desktop_window
from aurora.gui.tray import generate_shield_icon
from aurora.ipc import AuroraIPCClient, AuroraIPCServer, IPCConnectionInfo


class TestLoopbackIPCAndRingBuffer:
    def test_ipc_auth_state_controls_assistant_and_shutdown(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "ipc.db"))
        engine = DefenseEngine(
            db,
            mode="OBSERVE",
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
        )
        worker = LlamaWorkerManager(
            installer=LLMInstaller(tmp_path / "no_llm"),
            vram_free_provider=lambda: None,
        )
        asst = AssistantService(db, defense_engine=engine, worker=worker)
        shutdown_called = threading.Event()
        state_path = tmp_path / "ipc_state.json"

        ipc = AuroraIPCServer(
            db,
            defense_engine=engine,
            state_path=state_path,
            on_shutdown=shutdown_called.set,
            assistant_service=asst,
            models_dir=str(tmp_path / "models"),
            llm_dir=str(tmp_path / "no_llm"),
        )
        info = ipc.start()
        try:
            assert state_path.exists()
            loaded = IPCConnectionInfo.load(state_path)
            assert loaded is not None and loaded.port == info.port

            # 1. Unauthorized API call must return 401
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"{info.base_url}/api/state", timeout=3.0)
            assert exc_info.value.code == 401

            # 2. Root HTML GUI and bundled Aurora logo serve cleanly
            with urllib.request.urlopen(f"{info.base_url}/", timeout=3.0) as resp:
                html = resp.read().decode("utf-8")
                assert "Aurora Defender" in html
                assert "/api/stream" in html
                assert "/assets/logo.png" in html
            with urllib.request.urlopen(f"{info.base_url}/assets/logo.png", timeout=3.0) as resp:
                png_bytes = resp.read()
                assert png_bytes[:4] == b"\x89PNG"

            # 3. Authenticated client discovers & reads live ring-buffer state
            client = AuroraIPCClient.discover(state_path)
            assert client is not None

            ipc.on_snapshot(SystemSnapshotV2(cpu_pct=21.5, ram_pct=48.0, disk_pct=52.0, workload_tag="browsing"))
            ipc.on_snapshot(SystemSnapshotV2(cpu_pct=27.0, ram_pct=49.0, disk_pct=52.0, workload_tag="browsing"))
            state = client.get("/api/state")
            assert state["snapshot"]["cpu_pct"] == 27.0
            assert state["history"]["cpu"][-2:] == [21.5, 27.0]

            # 4. Mode switch, panic, unpanic
            mres = client.post("/api/mode", {"mode": "assist"})
            assert mres["mode"] == "ASSIST"
            pres = client.post("/api/panic")
            assert pres["mode"] == "OBSERVE"
            assert client.post("/api/unpanic")["ok"] is True

            # 5. Alert dismiss & mark normal
            al = Alert(module="module_b", severity="warning", title="IPC test alert")
            db.record_alert(al)
            assert client.post("/api/alerts/normal", {"alert_id": al.id})["ok"] is True
            assert client.post("/api/alerts/dismiss", {"alert_id": al.id})["ok"] is True

            # 6. Assistant open -> ask -> close (0 MB VRAM unload)
            op = client.post("/api/assistant/open")
            assert op["ok"] is True and op["backend"] == "grounded"
            ans = client.post("/api/assistant/ask", {"question": "What is my status?"})
            assert ans["ok"] is True and ans["backend"] == "grounded" and ans["text"]
            cl = client.post("/api/assistant/close")
            assert cl["ok"] is True

            # 7. Graceful shutdown signal
            assert client.post("/api/shutdown")["ok"] is True
            assert shutdown_called.wait(timeout=2.0)
        finally:
            ipc.stop()
            db.close_all()

        # ipc_state.json cleaned up on stop
        assert not state_path.exists()


class TestDesktopAssetsAndSlimCLI:
    def test_shield_icon_generates_valid_windows_ico(self, tmp_path: Path) -> None:
        ico = generate_shield_icon(tmp_path / "aurora.ico", variant="brand")
        assert ico.exists()
        raw = ico.read_bytes()
        assert raw[:4] == b"\x00\x00\x01\x00"  # Standard Windows ICO header
        assert len(raw) > 500

    def test_open_desktop_window_rejects_non_loopback_urls(self) -> None:
        with pytest.raises(ValueError, match="non-loopback"):
            open_desktop_window("https://example.com/")

    def test_slim_cli_does_not_eagerly_import_textual(self) -> None:
        code = "import sys, aurora_cli; print('textual' in sys.modules)"
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
        assert proc.stdout.strip() == "False"

    def test_logging_stream_and_safe_rotator_never_recurse_on_permission_error(self, tmp_path: Path) -> None:
        import contextlib
        import logging
        import aurora_cli

        log_file = tmp_path / "aurora_test.log"
        handler = aurora_cli._SafeRotatingFileHandler(str(log_file), maxBytes=64, backupCount=1, encoding="utf-8")
        logger = logging.getLogger("aurora")
        orig_handlers = list(logger.handlers)
        logger.handlers = [handler]
        try:
            # Force PermissionError inside shouldRollover (exact Windows lock failure mode)
            def _boom(_record):
                raise PermissionError(13, "Permission denied")

            handler.shouldRollover = _boom  # type: ignore[method-assign]
            stream = aurora_cli._LoggingStream(logging.WARNING)
            with contextlib.redirect_stderr(stream):
                # Must NOT raise RecursionError or PermissionError!
                stream.write("simulated collector warning line\n")
                stream.flush()
        finally:
            handler.close()
            logger.handlers = orig_handlers

    def test_ipc_state_payload_never_blocks_on_llm_hash_verification(self, tmp_path: Path, monkeypatch) -> None:
        import json
        import time
        from aurora.assistant.installer import LLMInstaller

        llm_dir = tmp_path / "llm"
        llm_dir.mkdir()
        (llm_dir / "llama-server.exe").write_bytes(b"fake-bin")
        (llm_dir / "model.gguf").write_bytes(b"fake-gguf")
        manifest = {
            "binary_file": "llama-server.exe",
            "model_file": "model.gguf",
            "files_sha256": {
                "llama-server.exe": "0" * 64,
                "model.gguf": "0" * 64,
            },
        }
        (llm_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

        def _slow_verify(self_inst: LLMInstaller):
            time.sleep(0.4)
            return manifest

        monkeypatch.setattr(LLMInstaller, "verify", _slow_verify)

        db = MetricsDB(str(tmp_path / "metrics.db"))
        ipc = AuroraIPCServer(db, llm_dir=str(llm_dir), state_path=tmp_path / "ipc.json")
        try:
            t0 = time.perf_counter()
            first = ipc.build_state_payload()
            elapsed = time.perf_counter() - t0
            assert elapsed < 0.25, f"build_state_payload blocked on LLM verify ({elapsed:.2f}s)"
            assert first["llm_install"]["installed"] is True

            # Wait for background verification to complete and cache verified=True
            deadline = time.monotonic() + 2.0
            verified = False
            while time.monotonic() < deadline:
                if ipc.build_state_payload()["llm_install"]["verified"]:
                    verified = True
                    break
                time.sleep(0.05)
            assert verified is True
        finally:
            ipc.stop()
            db.close_all()

    def test_fast_windows_process_snapshot_and_cpu_deltas(self) -> None:
        import os
        from aurora.telemetry.win_procs import WinCpuDeltaTracker, snapshot_windows_processes

        entries = snapshot_windows_processes()
        if os.name != "nt":
            assert entries is None
            return
        assert entries is not None and len(entries) > 5
        pids = {e.pid for e in entries}
        assert os.getpid() in pids
        sampler = WinCpuDeltaTracker()
        pcts1 = sampler.compute_cpu_percents(entries, logical_cpus=4)
        pcts2 = sampler.compute_cpu_percents(entries, logical_cpus=4)
        assert os.getpid() in pcts1 and os.getpid() in pcts2
        assert all(0.0 <= v <= 100.0 for v in pcts2.values())

    def test_warning_banner_dismissal_persists_across_state_ticks(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "warn_dismiss.db"))
        warnings = ["Baseline drift observed on compile workload (full readable message)"]
        ipc = AuroraIPCServer(
            db,
            state_path=tmp_path / "ipc_warn.json",
            warning_provider=lambda: list(warnings),
            llm_dir=str(tmp_path / "no_llm"),
        )
        info = ipc.start()
        try:
            client = AuroraIPCClient(info)
            s1 = client.get("/api/state")
            assert warnings[0] in s1["warnings"]
            assert client.post("/api/warnings/dismiss", {"message": warnings[0]})["ok"] is True
            s2 = client.get("/api/state")
            assert warnings[0] not in s2["warnings"]
        finally:
            ipc.stop()
            db.close_all()

    def test_ipc_state_serializes_action_records_and_blocks_custom_llm_urls(self, tmp_path: Path) -> None:
        from aurora.response.actions import ActionRecord

        db = MetricsDB(str(tmp_path / "ipc_actions.db"))
        engine = DefenseEngine(
            db,
            mode="ASSIST",
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
        )
        # Insert real pending & executed ActionRecord rows (exact regression for screen-recording freeze!)
        rec_pending = ActionRecord(
            incident_id="inc-001",
            action_type="block_endpoint",
            target={"remote_ip": "198.51.100.10", "endpoint": "198.51.100.10:443"},
            justification="test pending",
            mode="ASSIST",
            status="pending",
        )
        rec_exec = ActionRecord(
            incident_id="inc-002",
            action_type="suspend_process",
            target={"pid": 12345, "name": "demo.exe"},
            justification="test exec",
            mode="AUTO",
            status="executed",
            executed_at="2026-12-25T12:00:00+00:00",
        )
        engine.response._save_action(rec_pending)
        engine.response._save_action(rec_exec)

        ipc = AuroraIPCServer(
            db,
            defense_engine=engine,
            state_path=tmp_path / "ipc_act.json",
            models_dir=str(tmp_path / "models"),
            llm_dir=str(tmp_path / "llm"),
        )
        info = ipc.start()
        try:
            client = AuroraIPCClient(info)
            state = client.get("/api/state")
            assert len(state["actions"]) == 2
            by_id = {a["action_id"]: a for a in state["actions"]}
            assert by_id[rec_pending.action_id]["timestamp"] == rec_pending.created_at
            assert by_id[rec_pending.action_id]["reversible"] is True
            assert by_id[rec_exec.action_id]["status"] == "executed"
            assert "2026-12-25" in by_id[rec_exec.action_id]["result"]

            # Custom URLs / paths / hashes MUST be rejected on the HTTP API
            for bad_body in (
                {"server": "https://evil.example/server.zip"},
                {"model": "https://evil.example/model.gguf"},
                {"model_sha256": "0" * 64},
                {"server_sha256": "0" * 64},
            ):
                with pytest.raises(RuntimeError, match="CLI-only|disabled on the HTTP API"):
                    client.post("/api/llm/install", bad_body)
        finally:
            ipc.stop()
            db.close_all()
