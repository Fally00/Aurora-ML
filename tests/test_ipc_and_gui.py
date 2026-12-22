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
