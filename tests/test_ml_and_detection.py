"""Phase 3 tests: feature schema, pure-NumPy ML, safe registry, and detection layers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from Core.schema_v2 import SystemSnapshotV2
from aurora.detect.ml_detector import MLDetectionEngine
from aurora.detect.network_analyzer import NetworkBehaviorAnalyzer
from aurora.detect.process_analyzer import ProcessBehaviorAnalyzer
from aurora.detect.signals import DetectionSignal
from aurora.detect.temporal import TemporalAnomalyDetector
from aurora.ml.features import FEATURE_NAMES, extract_feature_vector, feature_schema_hash
from aurora.ml.models import IsolationForestModel, SoftmaxWorkloadModel
from aurora.ml.registry import ArtifactIntegrityError, ModelRegistry
from aurora.ml.training import (
    chronological_purged_split,
    train_anomaly_model,
    train_workload_model,
)
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkEvent
from aurora.telemetry.process_tracker import ProcessLifecycleEvent, ProcessRecord
from aurora.workload.profiles import WorkloadProfileStore


def _make_synthetic_dataset(seed: int = 7) -> tuple[np.ndarray, list[str]]:
    """Generate distinct multi-class telemetry distributions for pipeline/algorithm tests."""
    rng = np.random.default_rng(seed)
    n_per_class = 60
    d = len(FEATURE_NAMES)

    # Idle: low cpu, low bw, low gpu
    idle = rng.normal(loc=0.0, scale=1.0, size=(n_per_class, d))
    idle[:, 0] = rng.normal(6.0, 2.0, n_per_class).clip(0, 100)
    idle[:, 2] = idle[:, 0]
    idle[:, 4] = rng.normal(38.0, 2.0, n_per_class).clip(0, 100)
    idle[:, 8] = rng.normal(2.5, 0.4, n_per_class).clip(0, 15)
    idle[:, 11] = rng.normal(2.0, 1.0, n_per_class).clip(0, 100)

    # Compile: high cpu, low gpu, low bw
    comp = rng.normal(loc=0.0, scale=1.0, size=(n_per_class, d))
    comp[:, 0] = rng.normal(78.0, 6.0, n_per_class).clip(0, 100)
    comp[:, 2] = comp[:, 0]
    comp[:, 4] = rng.normal(65.0, 3.0, n_per_class).clip(0, 100)
    comp[:, 8] = rng.normal(3.0, 0.5, n_per_class).clip(0, 15)
    comp[:, 11] = rng.normal(4.0, 2.0, n_per_class).clip(0, 100)

    # Gaming: moderate-high cpu, high gpu & vram
    game = rng.normal(loc=0.0, scale=1.0, size=(n_per_class, d))
    game[:, 0] = rng.normal(48.0, 5.0, n_per_class).clip(0, 100)
    game[:, 2] = game[:, 0]
    game[:, 4] = rng.normal(72.0, 4.0, n_per_class).clip(0, 100)
    game[:, 8] = rng.normal(5.5, 0.5, n_per_class).clip(0, 15)
    game[:, 11] = rng.normal(86.0, 5.0, n_per_class).clip(0, 100)
    game[:, 12] = rng.normal(70.0, 5.0, n_per_class).clip(0, 100)
    game[:, 13] = 1.0

    X = np.vstack([idle, comp, game])
    y = ["idle"] * n_per_class + ["compile"] * n_per_class + ["gaming"] * n_per_class
    return X, y


class TestFeatureSchemaAndSplits:
    def test_extract_feature_vector_sanitizes_and_matches_schema(self) -> None:
        snap = SystemSnapshotV2(
            cpu_pct=42.0,
            ram_pct=55.0,
            disk_pct=60.0,
            bandwidth_kbps=500.0,
            packet_rate_pps=120.0,
            gpu_util_pct=None,
            bw_spike=float("inf"),
        )
        vec = extract_feature_vector(snap, process_count=120, external_conn_count=8)
        assert vec.shape == (len(FEATURE_NAMES),)
        assert np.all(np.isfinite(vec))
        assert vec[13] == 0.0  # gpu_present
        assert vec[14] == 120.0
        assert vec[15] == 8.0
        assert len(feature_schema_hash()) == 64

    def test_chronological_purged_split_has_zero_overlap(self) -> None:
        tr, va, te = chronological_purged_split(100, purge_gap=5)
        assert tr.stop + 5 == va.start
        assert va.stop + 5 == te.start
        assert te.stop == 100


class TestModelsAndSafeRegistry:
    def test_isolation_forest_detects_outliers_and_roundtrips_safely(self, tmp_path: Path) -> None:
        X, _ = _make_synthetic_dataset()
        idle_X = X[:60]

        registry = ModelRegistry(tmp_path / "models")
        report = train_anomaly_model(
            idle_X,
            registry=registry,
            model_name="anomaly_idle",
            workload="idle",
            version="v1",
            seed=42,
        )
        assert report.train_rows > 0 and report.val_rows > 0 and report.test_rows > 0
        assert report.manifest is not None

        loaded, manifest = registry.load("anomaly_idle")
        assert isinstance(loaded, IsolationForestModel)
        assert manifest.version == "v1"

        # Normal idle sample vs extreme outlier
        normal_score, _ = loaded.score_one_explain(idle_X[-1])
        outlier = idle_X[0].copy()
        outlier[0] = 99.0   # CPU 99%
        outlier[8] = 14.0   # huge bandwidth
        outlier[15] = 400.0  # massive external connections
        outlier_score, drivers = loaded.score_one_explain(outlier)
        assert outlier_score > normal_score
        assert drivers  # explainable top contributors

    def test_registry_rejects_tampering_pickle_and_supports_rollback(self, tmp_path: Path) -> None:
        X, y = _make_synthetic_dataset()
        registry = ModelRegistry(tmp_path / "models")

        r1 = train_workload_model(X, y, registry=registry, version="v1", seed=1)
        assert r1.metrics["test_accuracy"] >= 0.85

        r2 = train_workload_model(X, y, registry=registry, version="v2", seed=2)
        assert registry.get_active_version("workload_classifier") == "v2"
        assert r2.metrics["test_macro_f1"] >= 0.85

        # Rollback returns to v1
        rolled = registry.rollback("workload_classifier")
        assert rolled.version == "v1"
        assert registry.get_active_version("workload_classifier") == "v1"

        # Tampering with weights.npz must be caught by SHA-256 check
        v2_weights = tmp_path / "models" / "workload_classifier" / "v2" / "weights.npz"
        v2_weights.write_bytes(v2_weights.read_bytes() + b"TAMPER")
        with pytest.raises(ArtifactIntegrityError, match="SHA-256 mismatch"):
            registry.load("workload_classifier", version="v2")

        # Presence of a forbidden .pkl file in version dir is refused
        bad_pkl = tmp_path / "models" / "workload_classifier" / "v1" / "evil.pkl"
        bad_pkl.write_bytes(b"not a safe format")
        with pytest.raises(ArtifactIntegrityError, match="Forbidden pickle"):
            registry.verify_version("workload_classifier", "v1")


class TestProcessNetworkAndTemporalAnalyzers:
    def test_process_analyzer_flags_office_shell_encoded_and_respects_compile_context(self) -> None:
        analyzer = ProcessBehaviorAnalyzer()

        evil = ProcessRecord(
            pid=555,
            ppid=100,
            name="powershell.exe",
            parent_name="WINWORD.EXE",
            exe_path=r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            cmdline_summary="powershell.exe -w hidden -enc SQBFAFgAIAAoAE4AZQB3AC0ATwBiAGoAZQBjAHQA",
            ancestry=["WINWORD.EXE", "explorer.exe"],
        )
        sigs = analyzer.analyze(
            active_processes=[evil],
            lifecycle_events=[ProcessLifecycleEvent("started", "2026-12-17T12:00:00Z", evil)],
            workload="browsing",
        )
        rule_ids = {s.rule_id for s in sigs}
        assert "proc_office_spawn_shell" in rule_ids
        assert "proc_encoded_powershell" in rule_ids
        assert "proc_hidden_shell" in rule_ids

        # Temp exe during compile gets lower severity than during idle
        temp_proc = ProcessRecord(
            pid=777,
            ppid=200,
            name="helper.exe",
            parent_name="cl.exe",
            exe_path=r"C:\Users\dev\AppData\Local\Temp\helper.exe",
        )
        compile_sigs = analyzer.analyze(
            active_processes=[temp_proc],
            lifecycle_events=[ProcessLifecycleEvent("started", "2026-12-17T12:00:00Z", temp_proc)],
            workload="compile",
        )
        idle_sigs = analyzer.analyze(
            active_processes=[temp_proc],
            lifecycle_events=[ProcessLifecycleEvent("started", "2026-12-17T12:00:00Z", temp_proc)],
            workload="idle",
        )
        assert compile_sigs[0].severity == "info"
        assert idle_sigs[0].severity == "warning"
        assert idle_sigs[0].confidence > compile_sigs[0].confidence

    def test_network_analyzer_detects_lolbin_egress_high_risk_port_and_beaconing(self) -> None:
        analyzer = NetworkBehaviorAnalyzer(beacon_min_samples=5)
        proc = ProcessRecord(pid=900, ppid=10, name="powershell.exe", exe_path=r"C:\Windows\System32\powershell.exe")

        all_rules: set[str] = set()
        for i in range(7):
            conn = ConnectionRecord(
                pid=900,
                process_name="powershell.exe",
                protocol="tcp",
                local_addr="10.0.0.5",
                local_port=50000 + i,
                remote_addr="203.0.113.42",
                remote_port=4444,
                status="ESTABLISHED",
                first_seen=float(i * 10),
                last_seen=float(i * 10),
                is_private_remote=False,
                is_loopback=False,
            )
            sigs = analyzer.analyze(
                active_connections=[conn],
                network_events=[NetworkEvent("opened", "2026-12-17T12:00:00Z", conn)],
                processes_by_pid={900: proc},
                workload="idle",
                now_monotonic=1000.0 + i * 10.0,
            )
            all_rules.update(s.rule_id for s in sigs)

        assert "net_suspicious_process_egress" in all_rules
        assert "net_suspicious_remote_port" in all_rules
        assert "net_periodic_beaconing" in all_rules

    def test_temporal_suppresses_transient_spike_and_detects_sustained_and_sequence(self) -> None:
        td = TemporalAnomalyDetector(window_size=8, sustained_hits_required=5, cusum_threshold=10.0)

        # Single transient glitch should not trigger sustained anomaly
        sigs = td.observe_score(0.9, is_anomalous=True, workload="idle", now_monotonic=10.0)
        assert not any(s.rule_id == "temporal_sustained_anomaly" for s in sigs)

        # Sustained anomalies trigger
        emitted: list[DetectionSignal] = []
        for t in range(1, 7):
            emitted.extend(
                td.observe_score(0.85, is_anomalous=True, workload="idle", now_monotonic=20.0 + t)
            )
        assert any(s.rule_id == "temporal_sustained_anomaly" for s in emitted)

        # Multi-stage drop -> exec -> egress sequence
        stage_signals = [
            DetectionSignal(
                source="file_monitor",
                rule_id="file_exec",
                title="Executable created in temp",
                description="dropped exe",
                severity="warning",
                confidence=0.6,
                file_path=r"C:\Temp\drop.exe",
                evidence={"executable": True},
            ),
            DetectionSignal(
                source="process_behavior",
                rule_id="proc_unusual_location",
                title="Executed drop.exe",
                description="ran from temp",
                severity="warning",
                confidence=0.65,
                pid=4242,
                process_name="drop.exe",
                exe_path=r"C:\Temp\drop.exe",
            ),
            DetectionSignal(
                source="network_behavior",
                rule_id="net_suspicious_process_egress",
                title="Outbound C2",
                description="egress",
                severity="warning",
                confidence=0.7,
                pid=4242,
                process_name="drop.exe",
                remote_endpoint="198.51.100.7:4444",
            ),
        ]
        seq = td.observe_signals(stage_signals, workload="idle", now_monotonic=100.0)
        assert any(s.rule_id == "seq_drop_exec_egress" for s in seq)

    def test_ml_detection_engine_evaluates_loaded_model_in_context(self, tmp_path: Path) -> None:
        X, _ = _make_synthetic_dataset()
        registry = ModelRegistry(tmp_path / "models")
        train_anomaly_model(X[:60], registry=registry, model_name="anomaly_idle", workload="idle", version="v1")
        profiles = WorkloadProfileStore(tmp_path / "profiles.json", maturity_samples=10)
        for _ in range(15):
            profiles.update("idle", {"cpu_pct": 6.0, "ram_pct": 38.0, "bandwidth_kbps": 15.0}, trusted=True)

        engine = MLDetectionEngine(registry=registry, profiles=profiles)
        assert engine.status_summary()["state"] == "active"

        normal = engine.evaluate(SystemSnapshotV2(cpu_pct=6.5, ram_pct=38.0, bandwidth_kbps=15.0), workload="idle")
        spike = engine.evaluate(
            SystemSnapshotV2(cpu_pct=96.0, ram_pct=90.0, bandwidth_kbps=95000.0, packet_rate_pps=50000.0),
            workload="idle",
        )
        assert spike.combined_score > normal.combined_score
        assert spike.is_anomalous is True
        assert spike.signals
