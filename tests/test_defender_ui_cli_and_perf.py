"""Phase 6 & 7 tests: operational UI integration, CLI subcommands, performance & shutdown."""

from __future__ import annotations

import asyncio
import csv
import os
import time
from pathlib import Path

import psutil
from textual.widgets import Static

import aurora_cli
from Core.schema_v2 import SystemSnapshotV2
from Data.collector_v2 import take_snapshot
from Data.storage import MetricsDB
from aurora.detect.signals import DetectionSignal
from aurora.engine import DefenseEngine
from aurora.telemetry.network_tracker import NetworkTracker
from aurora.telemetry.process_tracker import ProcessRecord, ProcessTracker
from aurora_ui import (
    AuroraApp,
    ParsedCommand,
    format_alert_time,
    format_alert_title,
    parse_command,
)


def _pilot(app: AuroraApp, fn, *, size=(120, 40)):
    async def runner():
        async with app.run_test(size=size) as pilot:
            await pilot.pause()
            await fn(pilot)
    asyncio.run(runner())


class TestOperationalDashboardIntegration:
    def test_defense_commands_parse_cleanly(self) -> None:
        assert parse_command("mode assist") == ParsedCommand("mode", "assist")
        assert parse_command("panic") == ParsedCommand("panic")
        assert parse_command("unpanic") == ParsedCommand("unpanic")
        assert parse_command("incidents 5") == ParsedCommand("incidents", "5")
        assert parse_command("inspect abc123") == ParsedCommand("inspect", "abc123")
        assert parse_command("approve act1") == ParsedCommand("approve", "act1")
        assert parse_command("undo act1") == ParsedCommand("undo", "act1")
        assert parse_command("models") == ParsedCommand("models")
        assert parse_command("health") == ParsedCommand("health")
        assert parse_command("workloads") == ParsedCommand("workloads")

    def test_dashboard_displays_defense_state_and_handles_mode_panic_inspect(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "ui_def.db"))
        try:
            engine = DefenseEngine(
                db,
                mode="OBSERVE",
                models_dir=tmp_path / "models",
                profiles_path=tmp_path / "profiles.json",
                quarantine_dir=tmp_path / "vault",
                audit_log_path=tmp_path / "audit.jsonl",
                mode_config_path=tmp_path / "mode.json",
                emergency_disable_path=tmp_path / "disabled",
                process_tracker=ProcessTracker(process_enumerator=lambda: [ProcessRecord(pid=10, ppid=4, name="explorer.exe")]),
                network_tracker=NetworkTracker(connection_enumerator=lambda: []),
            )
            snap = SystemSnapshotV2(cpu_pct=5.0, ram_pct=40.0, disk_pct=50.0, bandwidth_kbps=20.0)
            db.insert(snap)
            engine.process_snapshot(snap)
            engine.incidents.ingest_signals([
                DetectionSignal(
                    source="process_behavior",
                    rule_id="proc_encoded_powershell",
                    title="Encoded PowerShell",
                    description="test",
                    severity="warning",
                    confidence=0.78,
                    workload="idle",
                    pid=4444,
                    process_name="powershell.exe",
                )
            ])

            app = AuroraApp(db, defense_engine=engine)

            async def scenario(pilot):
                header = app.query_one("#header", Static).content.plain
                assert "MODE=OBSERVE" in header
                summary = app.query_one("#process-summary", Static).content.plain
                assert "DEFENSE OBSERVE" in summary
                assert "Incidents: 1" in summary

                app.execute_command(ParsedCommand("mode", "assist"))
                await pilot.pause()
                assert engine.response.mode == "ASSIST"
                assert "MODE=ASSIST" in app.query_one("#header", Static).content.plain

                app.execute_command(ParsedCommand("inspect"))
                app.execute_command(ParsedCommand("models"))
                app.execute_command(ParsedCommand("health"))
                app.execute_command(ParsedCommand("workloads"))

                # Emergency panic via key 'x' forces OBSERVE
                await pilot.press("x")
                await pilot.pause()
                assert engine.response.emergency_disabled is True
                assert engine.response.mode == "OBSERVE"
                assert "PANIC/OBSERVE" in app.query_one("#header", Static).content.plain

                # Console expand/shrink via 'c' and multi-line wrapped help
                assert app.console_expanded is False
                await pilot.press("c")
                await pilot.pause()
                assert app.console_expanded is True
                app.execute_command(ParsedCommand("help"))
                await pilot.pause()
                await pilot.press("c")
                await pilot.pause()
                assert app.console_expanded is False

            _pilot(app, scenario)
        finally:
            db.close_all()

    def test_alert_time_and_title_formatting_and_standard_terminal_console_height(self, tmp_path: Path) -> None:
        from Core.alerts import Alert

        formatted = format_alert_time("2026-12-20T19:08:23.168+00:00")
        assert len(formatted) == 8 and formatted.count(":") == 2 and "+00" not in formatted
        assert format_alert_time("2026-11-17 01:02:03") == "01:02:03"

        alert = Alert(
            module="module_b",
            severity="warning",
            title="Watched file deleted",
            signals={"path": r"C:\Users\dev\Documents\report.docx"},
        )
        assert format_alert_title(alert) == "Watched file deleted: report.docx"

        db = MetricsDB(str(tmp_path / "std_term.db"))
        try:
            app = AuroraApp(db)

            async def check_30_row(_pilot):
                # Standard 120x30 Windows Terminal gives console 8 rows (6 inner lines), not 3
                assert app.query_one("#console").region.height >= 8
                assert app.query_one("#command").region.bottom <= 30

            _pilot(app, check_30_row, size=(120, 30))
        finally:
            db.close_all()


class TestDefenderCliCommands:
    def test_train_models_verify_and_audit_cli(self, tmp_path: Path, capsys) -> None:
        csv_path = tmp_path / "telemetry.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["workload_tag", "cpu_pct", "ram_pct", "disk_pct", "bandwidth_kbps", "packet_rate_pps", "gpu_util_pct"],
            )
            writer.writeheader()
            for i in range(40):
                writer.writerow({
                    "workload_tag": "idle",
                    "cpu_pct": 5.0 + (i % 4),
                    "ram_pct": 40.0,
                    "disk_pct": 50.0,
                    "bandwidth_kbps": 15.0,
                    "packet_rate_pps": 10.0,
                    "gpu_util_pct": 2.0,
                })
            for i in range(40):
                writer.writerow({
                    "workload_tag": "compile",
                    "cpu_pct": 78.0 + (i % 6),
                    "ram_pct": 65.0,
                    "disk_pct": 52.0,
                    "bandwidth_kbps": 40.0,
                    "packet_rate_pps": 25.0,
                    "gpu_util_pct": 3.0,
                })

        models_dir = tmp_path / "models"
        rc = aurora_cli.main([
            "train", "--csv", str(csv_path), "--models-dir", str(models_dir), "--model-type", "all", "--seed", "7"
        ])
        assert rc == 0
        out = capsys.readouterr().out
        assert "anomaly_global" in out
        assert "workload_classifier" in out

        assert aurora_cli.main(["models", "verify", "--models-dir", str(models_dir)]) == 0
        assert "OK" in capsys.readouterr().out

        audit_file = tmp_path / "audit.jsonl"
        assert aurora_cli.main(["audit", "--verify", "--path", str(audit_file)]) == 0
        assert "VALID" in capsys.readouterr().out


class TestPerformanceAndWindowsIntegration:
    def test_bounded_queue_drops_without_blocking_and_shuts_down_fast(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "perf.db"))
        try:
            engine = DefenseEngine(
                db,
                models_dir=tmp_path / "models",
                profiles_path=tmp_path / "profiles.json",
                quarantine_dir=tmp_path / "vault",
                audit_log_path=tmp_path / "audit.jsonl",
                mode_config_path=tmp_path / "mode.json",
                emergency_disable_path=tmp_path / "disabled",
                process_tracker=ProcessTracker(process_enumerator=lambda: []),
                network_tracker=NetworkTracker(connection_enumerator=lambda: []),
                queue_maxsize=16,
            )
            snap = SystemSnapshotV2(cpu_pct=5.0, ram_pct=40.0)
            for _ in range(30):
                engine.submit_snapshot(snap)
            assert engine.dropped_events >= 14

            engine.start()
            t0 = time.monotonic()
            engine.stop(timeout=3.0)
            shutdown_s = time.monotonic() - t0
            assert shutdown_s < 2.0
            assert not engine.is_active
        finally:
            db.close_all()

    def test_live_host_snapshot_and_inference_latency(self, tmp_path: Path) -> None:
        """Real host integration test: live psutil snapshot + real process/network trackers."""
        db = MetricsDB(str(tmp_path / "live.db"))
        try:
            engine = DefenseEngine(
                db,
                models_dir=tmp_path / "models",
                profiles_path=tmp_path / "profiles.json",
                quarantine_dir=tmp_path / "vault",
                audit_log_path=tmp_path / "audit.jsonl",
                mode_config_path=tmp_path / "mode.json",
                emergency_disable_path=tmp_path / "disabled",
                poll_subsystems_every_n_ticks=1,
            )
            snap = take_snapshot()
            assert snap.ram_total_mb > 0
            assert snap.disk_total_gb > 0

            t0 = time.monotonic()
            engine.process_snapshot(snap)
            elapsed_ms = (time.monotonic() - t0) * 1000.0

            state = engine.state_snapshot()
            assert state.active_processes_count > 0
            assert state.latest_inference_ms < 250.0
            assert elapsed_ms < 5000.0
            rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 ** 2)
            assert rss_mb > 0
        finally:
            db.close_all()
