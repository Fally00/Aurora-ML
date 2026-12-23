"""Comprehensive CLI subcommand tests for aurora_cli and python -m aurora."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

import aurora_cli
from Core.alerts import Alert
from Core.schema_v2 import ProcessInfo, SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.detect.signals import DetectionSignal
from aurora.incidents import IncidentManager
from aurora.ml.features import FEATURE_NAMES
from aurora.ml.registry import ModelRegistry
from aurora.ml.training import train_anomaly_model
from aurora.response.actions import ActionExecutor, QuarantineVault
from aurora.response.audit import AuditLog
from aurora.response.engine import ResponseEngine


def test_status_without_and_with_snapshots(tmp_path: Path, capsys) -> None:
    db = MetricsDB(str(tmp_path / "status.db"))
    models_dir = tmp_path / "models"
    try:
        with (
            patch("aurora_cli.get_db", return_value=db),
            patch("aurora_cli.MODELS_DIR", str(models_dir)),
            patch("aurora.response.engine.AUTONOMY_CONFIG_PATH", str(tmp_path / "mode.json")),
            patch("aurora.response.engine.EMERGENCY_DISABLE_FILE", str(tmp_path / "disabled")),
            patch("aurora.response.engine.AUDIT_LOG_PATH", str(tmp_path / "audit.jsonl")),
        ):
            assert aurora_cli.main(["status"]) == 0
            out_empty = capsys.readouterr().out
            assert "No telemetry samples found." in out_empty
            assert "Protection mode:" in out_empty
            assert "Sensors:" in out_empty

            db.insert(
                SystemSnapshotV2(
                    timestamp="2026-12-20 19:00:00",
                    machine_id=aurora_cli.MACHINE_ID,
                    workload_tag="compile",
                    cpu_pct=55.0,
                    cpu_per_core_pct=[50.0, 60.0],
                    ram_pct=62.0,
                    ram_used_mb=9800.0,
                    ram_available_mb=6200.0,
                    ram_total_mb=16000.0,
                    disk_pct=48.0,
                    disk_free_gb=250.0,
                    disk_total_gb=500.0,
                    bandwidth_kbps=320.0,
                    packet_rate_pps=95.0,
                    bw_rolling_mean=250.0,
                    bw_spike=1.28,
                    gpu_util_pct=12.0,
                    gpu_mem_used_mb=1200.0,
                    gpu_mem_total_mb=8192.0,
                    gpu_mem_pct=14.6,
                    gpu_temp_c=45.0,
                    top_gpu_processes=[ProcessInfo(pid=99, name="app.exe", cpu_percent=4.0, gpu_memory_mb=600.0)],
                    collector_cpu_pct=0.15,
                    collector_rss_mb=72.0,
                )
            )
            assert aurora_cli.main(["status"]) == 0
            out_full = capsys.readouterr().out
            assert "Workload: compile" in out_full
            assert "Top memory process: app.exe" in out_full
            assert "Incidents recorded:" in out_full
    finally:
        db.close_all()


def test_alerts_health_incidents_and_models_rollback_cli(tmp_path: Path, capsys) -> None:
    db = MetricsDB(str(tmp_path / "cli.db"))
    models_dir = tmp_path / "models"
    try:
        db.record_alert(Alert(module="module_b", severity="warning", title="Test alert"))
        mgr = IncidentManager(db)
        inc = mgr.ingest_signals([
            DetectionSignal(
                source="process_behavior",
                rule_id="proc_encoded_powershell",
                title="Encoded PowerShell",
                description="test",
                severity="warning",
                confidence=0.80,
                workload="idle",
                pid=1234,
                process_name="powershell.exe",
            )
        ])[0]

        # Train two model versions so rollback can be tested via CLI
        rng = np.random.default_rng(1)
        X = rng.normal(10.0, 2.0, size=(50, len(FEATURE_NAMES)))
        reg = ModelRegistry(models_dir)
        train_anomaly_model(X, registry=reg, model_name="anomaly_global", version="v1")
        train_anomaly_model(X, registry=reg, model_name="anomaly_global", version="v2")

        with patch("aurora_cli.get_db", return_value=db):
            assert aurora_cli.main(["alerts", "--limit", "5"]) == 0
            assert "Test alert" in capsys.readouterr().out

            assert aurora_cli.main(["health"]) == 0
            health_json = json.loads(capsys.readouterr().out)
            assert "overall" in health_json

            assert aurora_cli.main(["incidents", "--limit", "5"]) == 0
            assert inc.id[:8] in capsys.readouterr().out

            assert aurora_cli.main(["incidents", "--inspect", inc.id[:8]]) == 0
            inspected = json.loads(capsys.readouterr().out)
            assert inspected["id"] == inc.id

            assert aurora_cli.main(["incidents", "--inspect", "doesnotexist"]) == 1
            capsys.readouterr()

            assert aurora_cli.main(["models", "list", "--models-dir", str(models_dir)]) == 0
            assert "v2" in capsys.readouterr().out

            assert aurora_cli.main(["models", "rollback", "anomaly_global", "--models-dir", str(models_dir)]) == 0
            assert "v1" in capsys.readouterr().out
    finally:
        db.close_all()


def test_response_cli_mode_actions_approve_undo_panic_and_audit(tmp_path: Path, capsys) -> None:
    db = MetricsDB(str(tmp_path / "resp_cli.db"))
    try:
        mgr = IncidentManager(db)
        suspect = tmp_path / "Temp" / "drop.exe"
        suspect.parent.mkdir()
        suspect.write_bytes(b"HARMLESS")
        inc = mgr.ingest_signals([
            DetectionSignal(
                source="file_monitor",
                rule_id="file_executable_change",
                title="Drop",
                description="drop",
                severity="warning",
                confidence=0.75,
                workload="idle",
                file_path=str(suspect),
                evidence={"executable": True},
            ),
            DetectionSignal(
                source="process_behavior",
                rule_id="proc_unusual_location",
                title="Temp exec",
                description="temp",
                severity="warning",
                confidence=0.70,
                workload="idle",
                file_path=str(suspect),
            ),
        ])[0]

        audit_path = tmp_path / "audit.jsonl"
        resp = ResponseEngine(
            storage=db,
            incidents=mgr,
            executor=ActionExecutor(vault=QuarantineVault(tmp_path / "vault")),
            audit_log=AuditLog(audit_path),
            mode="OBSERVE",
            mode_config_path=tmp_path / "mode.json",
            emergency_disable_path=tmp_path / "disabled",
        )

        with (
            patch("aurora_cli.get_db", return_value=db),
            patch("aurora_cli.ResponseEngine", return_value=resp),
            patch("aurora_cli.AuroraIPCClient.discover", return_value=None),
        ):
            assert aurora_cli.main(["mode", "assist"]) == 0
            assert "ASSIST" in capsys.readouterr().out

            _, pending = resp.handle_incident(inc)
            assert pending is not None

            assert aurora_cli.main(["actions", "--limit", "10"]) == 0
            assert pending.action_id in capsys.readouterr().out

            assert aurora_cli.main(["approve", pending.action_id]) == 0
            assert "executed" in capsys.readouterr().out
            assert not suspect.exists()

            assert aurora_cli.main(["undo", pending.action_id]) == 0
            assert "reverted" in capsys.readouterr().out
            assert suspect.exists()

            assert aurora_cli.main(["panic"]) == 0
            assert "OBSERVE" in capsys.readouterr().out

            assert aurora_cli.main(["audit", "--path", str(audit_path), "--limit", "10"]) == 0
            assert "emergency_disable" in capsys.readouterr().out

            assert aurora_cli.main(["audit", "--path", str(audit_path), "--verify"]) == 0
            assert "VALID" in capsys.readouterr().out
    finally:
        db.close_all()


def test_python_m_aurora_entrypoint_help() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "aurora", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert proc.returncode == 0
    assert "train" in proc.stdout
    assert "incidents" in proc.stdout
