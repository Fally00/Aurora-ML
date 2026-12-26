import csv
import json
import sqlite3
import zipfile

import pytest

from scripts.alert_metrics import evaluate_run, evaluate_scenarios
from scripts.overhead import summarize_samples
from scripts.run_scenarios import validate_scenario_request
from scripts.export_training_data import export_training_csv
from Data.storage import MetricsDB
from Core.schema_v2 import SystemSnapshotV2
from scripts.preprocess_datasets import (
    _assign_group_splits,
    classify_network_label,
    process_cicids,
    process_sweat,
)


def test_network_labels_are_normalized():
    assert classify_network_label("BENIGN") == ("benign", "benign")
    assert classify_network_label("DoS Hulk") == ("attack", "dos")
    assert classify_network_label("FTP-Patator") == ("attack", "brute_force")
    assert classify_network_label("PortScan") == ("attack", "port_scan")
    assert classify_network_label("nan") is None
    assert classify_network_label("") is None
    assert classify_network_label("UNKNOWN_GARBAGE") is None


def test_small_group_sets_do_not_create_empty_validation_splits():
    assert _assign_group_splits(["one", "two"]) == {"one": "train", "two": "train"}


def test_sweat_export_keeps_run_provenance_and_group_splits(tmp_path):
    archive_path = tmp_path / "sweat.zip"
    output = tmp_path / "sweat.csv"
    source_files = [
        f"preprocessed_data/Infra-A/cpu-1/cpu-1_data_{index:02}.csv"
        for index in range(1, 4)
    ]
    with zipfile.ZipFile(archive_path, "w") as archive:
        for source_file in source_files:
            archive.writestr(
                source_file,
                "cpu_mean,cpu_max,memory_util_gb\n10,15,2\n20,25,3\n",
            )

    count, details = process_sweat(archive_path, output)

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert count == 6
    assert details["split_groups"] == {"train": 1, "validation": 1, "test": 1}
    assert {row["source_file"] for row in rows} == set(source_files)
    assert {row["sequence_index"] for row in rows} == {"0", "1"}
    assert all(row["run_id"].startswith("Infra-A/cpu-1/run-") for row in rows)
    assert len({row["split"] for row in rows}) == 3


def test_cicids_export_splits_by_source_file(tmp_path):
    archive_path = tmp_path / "cicids.zip"
    output = tmp_path / "cicids.csv"
    source_files = ["Monday.csv", "Tuesday.csv", "Wednesday.csv"]
    with zipfile.ZipFile(archive_path, "w") as archive:
        for source_file in source_files:
            archive.writestr(
                source_file,
                "Timestamp,Flow Duration, Total Fwd Packets, Protocol,Label\n"
                "12:00:00,100,2,6,BENIGN\n",
            )

    count, details = process_cicids(archive_path, output)

    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert count == 3
    assert details["split_groups"] == {"train": 1, "validation": 1, "test": 1}
    assert {row["source_file"] for row in rows} == set(source_files)
    assert {row["run_id"] for row in rows} == {"Monday", "Tuesday", "Wednesday"}
    assert {row["sequence_index"] for row in rows} == {"0"}
    assert len({row["split"] for row in rows}) == 3


def test_training_csv_exports_typed_telemetry(tmp_path):
    db_path = tmp_path / "telemetry.sqlite"
    output = tmp_path / "training.csv"
    storage = MetricsDB(str(db_path))
    try:
        storage.insert(SystemSnapshotV2(
            timestamp="2026-12-01 12:00:00",
            timestamp_ns=1764590400000000000,
            machine_id="laptop",
            workload_tag="gaming",
            cpu_pct=72.5,
            ram_pct=65.0,
            disk_pct=55.0,
            bandwidth_kbps=1250.0,
            packet_rate_pps=900.0,
            gpu_util_pct=95.0,
            gpu_mem_pct=80.0,
            gpu_temp_c=71.0,
        ))
    finally:
        storage.close()

    count = export_training_csv(output, db_path=str(db_path))

    assert count == 1
    text = output.read_text(encoding="utf-8")
    assert "workload_tag" in text
    assert "gaming" in text
    assert "72.5" in text
    assert "1250.0" in text


def test_scenario_evaluation_computes_precision_recall_f1_and_false_alarms_rate():
    scenarios = [
        {
            "scenario": "expected-warning",
            "expected_count": 1,
            "expected_severity": "warning",
            "expected_title_prefix": "Watched file modified",
            "alert_ids": ["a1", "a2"],
        },
        {
            "scenario": "expected-critical",
            "expected_count": 1,
            "expected_severity": "critical",
            "expected_title_prefix": "Windows Security event log cleared",
            "alert_ids": ["a3"],
        },
    ]
    alerts = {
        "a1": {"module": "module_b", "severity": "warning", "title": "Watched file modified"},
        "a2": {"module": "module_b", "severity": "info", "title": "Unexpected extra alert"},
        "a3": {"module": "module_b", "severity": "critical", "title": "Windows Security event log cleared"},
        "a4": {"module": "module_b", "severity": "warning", "title": "Unattributed alert"},
    }

    result = evaluate_scenarios(scenarios, alerts, duration_seconds=1800)

    assert result["true_positives"] == 2
    assert result["false_positives"] == 2
    assert result["false_negatives"] == 0
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["f1"] == pytest.approx(2 / 3)
    assert result["false_alarms_per_hour"] == pytest.approx(4.0)


def test_scenario_evaluation_counts_missing_expected_alerts_as_false_negatives():
    result = evaluate_scenarios(
        [{"scenario": "missed", "expected_count": 1, "expected_severity": "warning", "expected_title_prefix": "File", "alert_ids": []}],
        {},
        duration_seconds=60,
    )

    assert result["true_positives"] == 0
    assert result["false_positives"] == 0
    assert result["false_negatives"] == 1
    assert result["recall"] == 0.0


def test_evaluate_run_reads_the_run_database_and_manifest(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({
        "duration_seconds": 3600,
        "scenarios": [{
            "scenario": "edit",
            "expected_count": 1,
            "expected_severity": "warning",
            "expected_title_prefix": "Watched file modified",
            "alert_ids": ["alert-1"],
        }],
    }), encoding="utf-8")
    connection = sqlite3.connect(run_dir / "alerts.sqlite")
    connection.execute("CREATE TABLE alerts (id TEXT, module TEXT, severity TEXT, title TEXT, grouped_count INTEGER)")
    connection.execute("INSERT INTO alerts VALUES (?, ?, ?, ?, ?)", ("alert-1", "module_b", "warning", "Watched file modified", 1))
    connection.commit()
    connection.close()

    result = evaluate_run(run_dir)

    assert result["true_positives"] == 1
    assert result["false_positives"] == 0
    assert result["precision"] == 1.0


def test_scenario_runner_requires_test_vm_flag_for_log_clear():
    with pytest.raises(PermissionError, match="--i-am-on-a-test-vm"):
        validate_scenario_request(["log-clear"], is_test_vm=False)

    validate_scenario_request(["watched-edit", "bulk-copy"], is_test_vm=False)
    validate_scenario_request(["log-clear"], is_test_vm=True)


def test_overhead_summary_compares_average_cpu_and_peak_rss_to_budgets():
    result = summarize_samples([
        {"cpu_percent": 0.4, "rss_mb": 80},
        {"cpu_percent": 1.2, "rss_mb": 160},
    ])

    assert result["cpu_percent_mean"] == pytest.approx(0.8)
    assert result["cpu_budget_pass"] is True
    assert result["rss_budget_pass"] is False
