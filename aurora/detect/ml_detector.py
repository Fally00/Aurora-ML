"""Unified ML & baseline contextual detection engine."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

import numpy as np

from Core.schema_v2 import SystemSnapshotV2
from aurora.detect.signals import DetectionSignal
from aurora.detect.temporal import TemporalAnomalyDetector
from aurora.health import ComponentHealth, HealthTracker, get_health_registry
from aurora.ml.features import extract_feature_vector
from aurora.ml.models import IsolationForestModel, SoftmaxWorkloadModel
from aurora.ml.registry import ArtifactIntegrityError, ModelRegistry
from aurora.telemetry.network_tracker import ConnectionRecord
from aurora.telemetry.process_tracker import ProcessRecord
from aurora.workload.profiles import BaselineDeviation, WorkloadProfileStore

LOGGER = logging.getLogger(__name__)

_IGNORE_PRIMARY_PROCS = frozenset({
    "aurora.exe", "auroragui.exe", "llama-server.exe",
    "system", "system idle process", "registry", "memory compression", "dwm.exe",
})


@dataclass
class MLTickResult:
    """Per-tick contextual ML inference output."""

    workload: str
    ml_score: Optional[float]
    ml_threshold: Optional[float]
    baseline_deviation: BaselineDeviation
    combined_score: float
    is_anomalous: bool
    model_version: Optional[str]
    inference_latency_ms: float
    top_contributors: list[str] = field(default_factory=list)
    signals: list[DetectionSignal] = field(default_factory=list)


class MLDetectionEngine:
    """Runs verified local IsolationForest + workload-contextual baselines + temporal analysis."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        profiles: WorkloadProfileStore,
        temporal: Optional[TemporalAnomalyDetector] = None,
    ) -> None:
        self._registry = registry
        self._profiles = profiles
        self._temporal = temporal or TemporalAnomalyDetector()
        self._lock = threading.Lock()
        self._anomaly_models: dict[str, tuple[IsolationForestModel, str]] = {}
        self._workload_model: Optional[tuple[SoftmaxWorkloadModel, str]] = None
        self._health = HealthTracker("ml_engine")
        get_health_registry().register(self._health)
        self.reload_models()

    @property
    def health(self) -> ComponentHealth:
        return self._health.snapshot()

    @property
    def temporal(self) -> TemporalAnomalyDetector:
        return self._temporal

    @property
    def workload_model(self) -> Optional[SoftmaxWorkloadModel]:
        with self._lock:
            return self._workload_model[0] if self._workload_model else None

    def status_summary(self) -> dict[str, Any]:
        with self._lock:
            loaded_anomaly = {k: v[1] for k, v in self._anomaly_models.items()}
            workload_ver = self._workload_model[1] if self._workload_model else None
        return {
            "state": "active" if (loaded_anomaly or workload_ver) else "baseline-only",
            "anomaly_models": loaded_anomaly,
            "workload_model": workload_ver,
            "profiles": self._profiles.summary(),
            "blocked_baseline_updates": self._profiles.blocked_updates,
        }

    def reload_models(self) -> dict[str, str]:
        """Verify SHA-256 and load all active models from the local registry."""
        loaded: dict[str, str] = {}
        anomaly_map: dict[str, tuple[IsolationForestModel, str]] = {}
        wl_model: Optional[tuple[SoftmaxWorkloadModel, str]] = None

        available = self._registry.list_models()
        for name in available:
            try:
                model, manifest = self._registry.load(name)
            except (ArtifactIntegrityError, FileNotFoundError, OSError, ValueError) as exc:
                LOGGER.warning("Refused to load model %s: %s", name, exc)
                self._health.record_error(exc, recoverable=True, model=name)
                continue
            if isinstance(model, IsolationForestModel):
                key = model.workload or "global"
                anomaly_map[key] = (model, f"{name}:{manifest.version}")
                loaded[name] = manifest.version
            elif isinstance(model, SoftmaxWorkloadModel):
                wl_model = (model, f"{name}:{manifest.version}")
                loaded[name] = manifest.version

        with self._lock:
            self._anomaly_models = anomaly_map
            self._workload_model = wl_model

        self._health.record_success(loaded_models=loaded)
        return loaded

    def evaluate(
        self,
        snapshot: SystemSnapshotV2,
        *,
        workload: str,
        processes: Sequence[ProcessRecord] = (),
        connections: Sequence[ConnectionRecord] = (),
        feature_vector: Optional[np.ndarray] = None,
        now_monotonic: Optional[float] = None,
    ) -> MLTickResult:
        """Evaluate one telemetry tick in workload context and update temporal state."""
        t0 = time.perf_counter()
        ext_conns = sum(1 for c in connections if c.is_outbound_external)
        proc_count = len(processes) if processes else len(snapshot.top_cpu_processes)
        vec = (
            feature_vector
            if feature_vector is not None
            else extract_feature_vector(snapshot, process_count=proc_count, external_conn_count=ext_conns)
        )

        # 1. Contextual per-workload statistical baseline evaluation
        heavy_procs = [p.name for p in processes if p.cpu_percent >= 10.0]
        if not heavy_procs:
            heavy_procs = [p.name for p in snapshot.top_cpu_processes if p.cpu_percent >= 10.0]
        metric_map: dict[str, Optional[float]] = {
            "cpu_pct": snapshot.cpu_pct,
            "ram_pct": snapshot.ram_pct,
            "disk_pct": snapshot.disk_pct,
            "bandwidth_kbps": snapshot.bandwidth_kbps,
            "packet_rate_pps": snapshot.packet_rate_pps,
            "gpu_util_pct": snapshot.gpu_util_pct,
            "process_count": float(proc_count),
            "external_connections": float(ext_conns),
        }
        deviation = self._profiles.evaluate(
            workload,
            metric_map,
            active_heavy_processes=heavy_procs,
        )

        # 2. Local Isolation Forest inference (prefer workload-specific model, fall back to global)
        with self._lock:
            model_entry = self._anomaly_models.get(workload) or self._anomaly_models.get("global")

        ml_score: Optional[float] = None
        ml_threshold: Optional[float] = None
        model_version: Optional[str] = None
        contributors: list[str] = list(deviation.violated_metrics)

        if model_entry is not None:
            model, model_version = model_entry
            try:
                ml_score, top_feats = model.score_one_explain(vec)
                ml_threshold = model.threshold
                for feat_name, zval in top_feats:
                    contributors.append(f"{feat_name} (z={zval:.1f})")
            except Exception as exc:
                LOGGER.warning("ML anomaly inference failed: %s", exc)
                self._health.record_error(exc, recoverable=True)

        # 3. Combine ML score + workload-contextual baseline deviation
        if ml_score is not None and ml_threshold is not None:
            # Normalize ML score relative to its calibrated threshold so threshold maps to ~0.55.
            ml_norm = min(1.0, max(0.0, 0.55 * (ml_score / max(ml_threshold, 1e-6))))
            if deviation.is_mature:
                combined = 0.55 * ml_norm + 0.45 * deviation.overall_score
            else:
                combined = ml_norm
            is_anomalous = (ml_score >= ml_threshold) or (deviation.is_mature and deviation.overall_score >= 0.72)
        else:
            combined = deviation.overall_score
            is_anomalous = deviation.is_mature and deviation.overall_score >= 0.72

        signals: list[DetectionSignal] = []

        # Emit single-tick contextual ML / baseline signal only when decisively anomalous
        # (transient borderline spikes still feed TemporalAnomalyDetector below so sustained
        # anomalies always trigger without spamming 1-second false positives).
        if is_anomalous and workload != "unknown":
            eligible_procs = [p for p in processes if p.name.casefold() not in _IGNORE_PRIMARY_PROCS]
            primary_proc = max(eligible_procs, key=lambda p: p.cpu_percent, default=None) if eligible_procs else None
            if ml_score is not None and ml_threshold is not None and ml_score >= (ml_threshold * 1.12):
                signals.append(
                    DetectionSignal(
                        source="ml_anomaly",
                        rule_id="ml_isolation_forest_anomaly",
                        title=f"ML anomaly detected during {workload} (score {ml_score:.2f} >= {ml_threshold:.2f})",
                        description=(
                            f"IsolationForest ({model_version}) flagged abnormal telemetry "
                            f"in {workload} context; top drivers: {', '.join(contributors[:4]) or 'n/a'}."
                        ),
                        severity="warning",
                        confidence=min(0.75, 0.40 + 0.35 * min(1.0, ml_score)),
                        workload=workload,
                        pid=primary_proc.pid if primary_proc else None,
                        process_name=primary_proc.name if primary_proc else None,
                        exe_path=primary_proc.exe_path if primary_proc else None,
                        model_version=model_version,
                        evidence={
                            "ml_score": round(ml_score, 4),
                            "threshold": round(ml_threshold, 4),
                            "top_contributors": contributors[:5],
                            "baseline_score": round(deviation.overall_score, 3),
                        },
                    )
                )
            elif deviation.violated_metrics and deviation.overall_score >= 0.80:
                signals.append(
                    DetectionSignal(
                        source="baseline_deviation",
                        rule_id="workload_baseline_violation",
                        title=f"Workload baseline violated during {workload}",
                        description=(
                            f"Observed metrics diverged from learned {workload} baseline: "
                            + "; ".join(deviation.violated_metrics[:3])
                        ),
                        severity="warning",
                        confidence=min(0.65, 0.35 + 0.30 * deviation.overall_score),
                        workload=workload,
                        pid=primary_proc.pid if primary_proc else None,
                        process_name=primary_proc.name if primary_proc else None,
                        exe_path=primary_proc.exe_path if primary_proc else None,
                        evidence=deviation.to_dict(),
                    )
                )

        # 4. Temporal persistence & change-point detection
        temporal_signals = self._temporal.observe_score(
            combined,
            is_anomalous=is_anomalous,
            workload=workload,
            top_contributors=contributors[:4],
            model_version=model_version,
            now_monotonic=now_monotonic,
        )
        signals.extend(temporal_signals)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self._health.record_success(
            inference_latency_ms=round(latency_ms, 3),
            active_model=model_version or "baseline-only",
        )
        return MLTickResult(
            workload=workload,
            ml_score=ml_score,
            ml_threshold=ml_threshold,
            baseline_deviation=deviation,
            combined_score=combined,
            is_anomalous=is_anomalous,
            model_version=model_version,
            inference_latency_ms=latency_ms,
            top_contributors=contributors[:5],
            signals=signals,
        )
