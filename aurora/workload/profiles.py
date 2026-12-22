"""Per-workload behavioral baselines with aging, persistence, and anti-poisoning guard."""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from aurora.workload.classifier import WORKLOAD_LABELS

LOGGER = logging.getLogger(__name__)

PROFILE_SCHEMA_VERSION = 1

# Minimum scale floors prevent tiny idle jitter from producing huge z-scores.
_METRIC_FLOORS: dict[str, float] = {
    "cpu_pct": 5.0,
    "ram_pct": 3.0,
    "disk_pct": 2.0,
    "bandwidth_kbps": 150.0,
    "packet_rate_pps": 60.0,
    "gpu_util_pct": 6.0,
    "process_count": 8.0,
    "external_connections": 5.0,
}

PROFILE_METRICS: tuple[str, ...] = tuple(_METRIC_FLOORS.keys())


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class MetricBaseline:
    """Decayed online statistics + bounded reservoir for robust median/MAD estimation."""

    ewma_mean: float = 0.0
    ewma_var: float = 0.0
    sample_count: int = 0
    min_value: float = 0.0
    max_value: float = 0.0
    recent: deque[float] = field(default_factory=lambda: deque(maxlen=256))

    def update(self, value: float, *, alpha: float = 0.02) -> None:
        val = float(value)
        if not math.isfinite(val):
            return
        if self.sample_count == 0:
            self.ewma_mean = val
            self.ewma_var = 0.0
            self.min_value = val
            self.max_value = val
        else:
            # Faster initial convergence, then steady aging at ``alpha``.
            effective_alpha = max(alpha, 1.0 / (self.sample_count + 1))
            diff = val - self.ewma_mean
            self.ewma_mean += effective_alpha * diff
            self.ewma_var = (1.0 - effective_alpha) * (self.ewma_var + effective_alpha * diff * diff)
            self.min_value = min(self.min_value, val)
            self.max_value = max(self.max_value, val)
        self.sample_count += 1
        self.recent.append(val)

    def center_and_scale(self, floor: float) -> tuple[float, float]:
        """Return robust (center, scale) using median/MAD when mature, else EWMA."""
        if len(self.recent) >= 20:
            ordered = sorted(self.recent)
            n = len(ordered)
            mid = n // 2
            median = ordered[mid] if n % 2 else 0.5 * (ordered[mid - 1] + ordered[mid])
            abs_devs = sorted(abs(x - median) for x in ordered)
            mad = abs_devs[mid] if n % 2 else 0.5 * (abs_devs[mid - 1] + abs_devs[mid])
            # 1.4826 converts MAD to Gaussian-consistent std.
            robust_std = max(1.4826 * mad, math.sqrt(max(self.ewma_var, 0.0)), floor)
            return median, robust_std
        std = max(math.sqrt(max(self.ewma_var, 0.0)), floor)
        return self.ewma_mean, std

    def z_score(self, value: float, floor: float) -> float:
        if self.sample_count < 5:
            return 0.0
        center, scale = self.center_and_scale(floor)
        return (float(value) - center) / scale

    def to_dict(self) -> dict[str, Any]:
        return {
            "ewma_mean": round(self.ewma_mean, 4),
            "ewma_var": round(self.ewma_var, 4),
            "sample_count": self.sample_count,
            "min_value": round(self.min_value, 4),
            "max_value": round(self.max_value, 4),
            "recent": [round(v, 3) for v in list(self.recent)[-64:]],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetricBaseline":
        obj = cls(
            ewma_mean=float(data.get("ewma_mean", 0.0)),
            ewma_var=float(data.get("ewma_var", 0.0)),
            sample_count=int(data.get("sample_count", 0)),
            min_value=float(data.get("min_value", 0.0)),
            max_value=float(data.get("max_value", 0.0)),
        )
        for v in data.get("recent", []):
            try:
                obj.recent.append(float(v))
            except (TypeError, ValueError):
                continue
        return obj


@dataclass
class WorkloadProfile:
    """Learned behavioral profile for a single workload label."""

    label: str
    sample_count: int = 0
    metrics: dict[str, MetricBaseline] = field(default_factory=dict)
    known_processes: dict[str, int] = field(default_factory=dict)
    updated_at: str = field(default_factory=_utc_now)

    def is_mature(self, min_samples: int = 30) -> bool:
        return self.sample_count >= min_samples

    def update(
        self,
        metric_values: Mapping[str, Optional[float]],
        process_names: Sequence[str] = (),
        *,
        alpha: float = 0.02,
        max_known_processes: int = 256,
    ) -> None:
        self.sample_count += 1
        for name, value in metric_values.items():
            if value is None or name not in _METRIC_FLOORS:
                continue
            baseline = self.metrics.get(name)
            if baseline is None:
                baseline = MetricBaseline()
                self.metrics[name] = baseline
            baseline.update(value, alpha=alpha)

        for pname in process_names:
            key = pname.strip().casefold()
            if not key:
                continue
            self.known_processes[key] = self.known_processes.get(key, 0) + 1

        if len(self.known_processes) > max_known_processes:
            # Keep the most frequently observed trusted processes.
            top = sorted(self.known_processes.items(), key=lambda kv: kv[1], reverse=True)[:max_known_processes]
            self.known_processes = dict(top)

        self.updated_at = _utc_now()

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "sample_count": self.sample_count,
            "updated_at": self.updated_at,
            "metrics": {k: v.to_dict() for k, v in self.metrics.items()},
            "known_processes": dict(self.known_processes),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "WorkloadProfile":
        return cls(
            label=str(data.get("label", "unknown")),
            sample_count=int(data.get("sample_count", 0)),
            updated_at=str(data.get("updated_at", _utc_now())),
            metrics={
                str(k): MetricBaseline.from_dict(v)
                for k, v in dict(data.get("metrics", {})).items()
                if isinstance(v, Mapping)
            },
            known_processes={
                str(k): int(v) for k, v in dict(data.get("known_processes", {})).items()
            },
        )


@dataclass(frozen=True, slots=True)
class BaselineDeviation:
    """Contextual evaluation of an observation against the active workload profile."""

    workload: str
    is_mature: bool
    overall_score: float  # [0.0, 1.0]
    z_scores: dict[str, float]
    violated_metrics: list[str]
    unfamiliar_processes: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "workload": self.workload,
            "is_mature": self.is_mature,
            "overall_score": round(self.overall_score, 3),
            "z_scores": {k: round(v, 2) for k, v in self.z_scores.items()},
            "violated_metrics": list(self.violated_metrics),
            "unfamiliar_processes": list(self.unfamiliar_processes),
        }


class WorkloadProfileStore:
    """Thread-safe, persistent store of per-workload profiles with anti-poisoning."""

    def __init__(
        self,
        path: Optional[str | Path] = None,
        *,
        decay_alpha: float = 0.02,
        maturity_samples: int = 30,
        min_learn_confidence: float = 0.55,
        snapshot_interval_samples: int = 120,
        drift_check_interval: int = 10,
        max_long_term_drift_z: float = 2.5,
    ) -> None:
        self._path = Path(path) if path is not None else None
        self._decay_alpha = decay_alpha
        self._maturity_samples = maturity_samples
        self._min_learn_confidence = min_learn_confidence
        self._snapshot_interval_samples = max(10, snapshot_interval_samples)
        self._drift_check_interval = max(1, drift_check_interval)
        self._max_long_term_drift_z = max_long_term_drift_z
        self._lock = threading.Lock()
        self._profiles: dict[str, WorkloadProfile] = {
            label: WorkloadProfile(label=label)
            for label in WORKLOAD_LABELS
            if label != "unknown"
        }
        self._blocked_updates = 0
        self._probationary_rejections = 0
        # Bounded persistent history (up to 3 trusted snapshots per workload) for durable rollback.
        self._trusted_snapshots: dict[str, list[dict[str, Any]]] = {}
        self._max_snapshots_per_workload = 3
        self._frozen_workloads: dict[str, dict[str, Any]] = {}
        if self._path is not None and self._path.exists():
            self.load()

    @property
    def blocked_updates(self) -> int:
        """Number of untrusted observations rejected to prevent baseline poisoning."""
        return self._blocked_updates

    @property
    def probationary_rejections(self) -> int:
        """Number of extreme-drift observations held back by the probationary guard."""
        return self._probationary_rejections

    def is_frozen(self, workload: str) -> bool:
        """Return True if long-term drift has frozen baseline updates for ``workload``."""
        with self._lock:
            return workload in self._frozen_workloads

    def frozen_report(self, workload: str) -> Optional[dict[str, Any]]:
        with self._lock:
            info = self._frozen_workloads.get(workload)
            return dict(info) if info is not None else None

    def unfreeze_workload(self, workload: str, *, accept_current_as_trusted: bool = False) -> bool:
        """Operator review action: unfreeze a drifted workload (optionally accepting current state)."""
        with self._lock:
            was_frozen = self._frozen_workloads.pop(workload, None) is not None
            if accept_current_as_trusted and workload in self._profiles:
                self._trusted_snapshots[workload] = [self._profiles[workload].to_dict()]
            return was_frozen

    def snapshot_trusted(self, workload: Optional[str] = None) -> list[str]:
        """Preserve a deep copy of current mature profile(s) for durable baseline rollback."""
        saved: list[str] = []
        with self._lock:
            targets = [workload] if workload else list(self._profiles.keys())
            for lbl in targets:
                prof = self._profiles.get(lbl)
                if prof is not None and prof.sample_count > 0:
                    hist = self._trusted_snapshots.setdefault(lbl, [])
                    hist.append(prof.to_dict())
                    if len(hist) > self._max_snapshots_per_workload:
                        self._trusted_snapshots[lbl] = hist[-self._max_snapshots_per_workload :]
                    saved.append(lbl)
        return saved

    def rollback_to_snapshot(self, workload: str, *, index: int = -1) -> bool:
        """Restore a workload profile to a preserved trusted snapshot and clear any drift freeze."""
        with self._lock:
            hist = self._trusted_snapshots.get(workload)
            if not hist:
                return False
            try:
                snap = hist[index]
            except IndexError:
                return False
            self._profiles[workload] = WorkloadProfile.from_dict(snap)
            self._frozen_workloads.pop(workload, None)
            return True

    def _detect_long_term_drift_unlocked(self, workload: str, *, max_drift_z: float) -> dict[str, Any]:
        prof = self._profiles.get(workload)
        hist = self._trusted_snapshots.get(workload)
        if prof is None or not hist:
            return {"workload": workload, "drifted": False, "drifted_metrics": []}
        anchor = WorkloadProfile.from_dict(hist[0])
        drifted_metrics: list[str] = []
        for name, floor in _METRIC_FLOORS.items():
            cur_b = prof.metrics.get(name)
            anc_b = anchor.metrics.get(name)
            if cur_b is None or anc_b is None or anc_b.sample_count < 10:
                continue
            cur_center, _ = cur_b.center_and_scale(floor)
            anc_center, anc_scale = anc_b.center_and_scale(floor)
            shift_z = abs(cur_center - anc_center) / max(anc_scale, floor)
            if shift_z >= max_drift_z:
                drifted_metrics.append(
                    f"{name} drifted {anc_center:.1f}->{cur_center:.1f} ({shift_z:.1f}σ)"
                )
        return {
            "workload": workload,
            "drifted": bool(drifted_metrics),
            "drifted_metrics": drifted_metrics,
            "retained_snapshots": len(hist),
        }

    def detect_long_term_drift(self, workload: str, *, max_drift_z: Optional[float] = None) -> dict[str, Any]:
        """Compare current profile centers against earliest retained trusted snapshot to catch slow creep."""
        threshold = self._max_long_term_drift_z if max_drift_z is None else max_drift_z
        with self._lock:
            return self._detect_long_term_drift_unlocked(workload, max_drift_z=threshold)

    def get_profile(self, workload: str) -> WorkloadProfile:
        with self._lock:
            profile = self._profiles.get(workload)
            if profile is None:
                profile = WorkloadProfile(label=workload)
                self._profiles[workload] = profile
            return profile

    def summary(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {
                label: {
                    "samples": prof.sample_count,
                    "mature": prof.is_mature(self._maturity_samples),
                    "known_processes": len(prof.known_processes),
                    "frozen": label in self._frozen_workloads,
                    "trusted_snapshots": len(self._trusted_snapshots.get(label, [])),
                    "updated_at": prof.updated_at,
                }
                for label, prof in self._profiles.items()
            }

    def update(
        self,
        workload: str,
        metrics: Mapping[str, Optional[float]],
        *,
        process_names: Sequence[str] = (),
        confidence: float = 1.0,
        trusted: bool = True,
        max_probation_z: float = 4.0,
    ) -> bool:
        """Update the workload baseline only when trusted, confident, and within drift bounds."""
        if not trusted:
            with self._lock:
                self._blocked_updates += 1
            return False
        if workload == "unknown" or workload not in WORKLOAD_LABELS:
            return False
        if confidence < self._min_learn_confidence:
            return False

        with self._lock:
            if workload in self._frozen_workloads:
                self._blocked_updates += 1
                return False

            profile = self._profiles.get(workload)
            if profile is None:
                profile = WorkloadProfile(label=workload)
                self._profiles[workload] = profile

            # Probationary drift guard on mature profiles: even if no detector fired,
            # reject extreme single-tick jumps and clamp per-update metric drift.
            clamped: dict[str, Optional[float]] = dict(metrics)
            if profile.is_mature(self._maturity_samples):
                for name, floor in _METRIC_FLOORS.items():
                    val = metrics.get(name)
                    base = profile.metrics.get(name)
                    if val is None or base is None or base.sample_count < 10:
                        continue
                    z = abs(base.z_score(val, floor))
                    if z > max_probation_z:
                        self._probationary_rejections += 1
                        return False
                    center, scale = base.center_and_scale(floor)
                    limit = 3.5 * scale
                    clamped[name] = max(center - limit, min(center + limit, float(val)))

                if not self._trusted_snapshots.get(workload):
                    self._trusted_snapshots[workload] = [profile.to_dict()]

            profile.update(clamped, process_names, alpha=self._decay_alpha)

            # Production drift monitoring & deliberate trusted-snapshot cadence:
            # freeze baseline updates on cumulative slow creep; otherwise periodically snapshot.
            if profile.is_mature(self._maturity_samples) and (
                profile.sample_count % self._drift_check_interval == 0
            ):
                drift = self._detect_long_term_drift_unlocked(
                    workload,
                    max_drift_z=self._max_long_term_drift_z,
                )
                if drift["drifted"]:
                    self._frozen_workloads[workload] = {
                        "frozen_at": _utc_now(),
                        "drifted_metrics": list(drift["drifted_metrics"]),
                        "sample_count": profile.sample_count,
                    }
                    LOGGER.warning(
                        "Long-term baseline drift detected for '%s' (%s); freezing updates until operator review.",
                        workload,
                        "; ".join(drift["drifted_metrics"]),
                    )
                elif (
                    profile.sample_count % self._snapshot_interval_samples == 0
                ):
                    hist = self._trusted_snapshots.setdefault(workload, [])
                    hist.append(profile.to_dict())
                    if len(hist) > self._max_snapshots_per_workload:
                        self._trusted_snapshots[workload] = hist[-self._max_snapshots_per_workload :]
        return True

    def evaluate(
        self,
        workload: str,
        metrics: Mapping[str, Optional[float]],
        *,
        active_heavy_processes: Sequence[str] = (),
        z_threshold: float = 3.5,
    ) -> BaselineDeviation:
        """Evaluate metrics and processes relative to the active workload baseline."""
        with self._lock:
            profile = self._profiles.get(workload)
            if profile is None:
                return BaselineDeviation(
                    workload=workload,
                    is_mature=False,
                    overall_score=0.0,
                    z_scores={},
                    violated_metrics=[],
                    unfamiliar_processes=[],
                )
            mature = profile.is_mature(self._maturity_samples)
            z_scores: dict[str, float] = {}
            violated: list[str] = []
            max_pos_z = 0.0

            for name, floor in _METRIC_FLOORS.items():
                val = metrics.get(name)
                baseline = profile.metrics.get(name)
                if val is None or baseline is None or baseline.sample_count < 10:
                    continue
                z = baseline.z_score(val, floor)
                z_scores[name] = z
                # Focus on upward resource spikes (or extreme downward drops if needed)
                if z >= z_threshold:
                    center, scale = baseline.center_and_scale(floor)
                    violated.append(
                        f"{name}={val:.1f} vs {workload} baseline {center:.1f}±{scale:.1f} (z={z:.1f})"
                    )
                    max_pos_z = max(max_pos_z, z)

            unfamiliar: list[str] = []
            if mature and profile.known_processes:
                for pname in active_heavy_processes:
                    key = pname.strip().casefold()
                    if key and key not in profile.known_processes:
                        unfamiliar.append(pname)

        # Map max positive z-score smoothly into [0, 1] only when profile is mature.
        if not mature:
            score = 0.0
        else:
            # Sigmoid centered around z=4.0
            score = 1.0 / (1.0 + math.exp(-(max_pos_z - 4.0) * 0.9)) if max_pos_z > 0 else 0.0
            if unfamiliar:
                score = min(1.0, max(score, 0.35 + 0.1 * min(len(unfamiliar), 3)))
            if not violated and not unfamiliar:
                score = min(score, 0.25)

        return BaselineDeviation(
            workload=workload,
            is_mature=mature,
            overall_score=score,
            z_scores=z_scores,
            violated_metrics=violated,
            unfamiliar_processes=unfamiliar,
        )

    def save(self) -> None:
        if self._path is None:
            return
        with self._lock:
            payload = {
                "schema_version": PROFILE_SCHEMA_VERSION,
                "saved_at": _utc_now(),
                "blocked_updates": self._blocked_updates,
                "probationary_rejections": self._probationary_rejections,
                "profiles": {k: v.to_dict() for k, v in self._profiles.items()},
                "trusted_snapshots": {
                    k: list(v[-self._max_snapshots_per_workload :])
                    for k, v in self._trusted_snapshots.items()
                    if v
                },
                "frozen_workloads": {k: dict(v) for k, v in self._frozen_workloads.items()},
            }
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(self._path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, self._path)

    def load(self) -> bool:
        if self._path is None or not self._path.exists():
            return False
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            if int(raw.get("schema_version", 0)) != PROFILE_SCHEMA_VERSION:
                LOGGER.warning("Ignoring incompatible workload profile schema at %s", self._path)
                return False
            profiles_raw = raw.get("profiles", {})
            snaps_raw = raw.get("trusted_snapshots", {})
            frozen_raw = raw.get("frozen_workloads", {})
            with self._lock:
                for label, pdata in profiles_raw.items():
                    if label in WORKLOAD_LABELS and isinstance(pdata, Mapping):
                        self._profiles[label] = WorkloadProfile.from_dict(pdata)
                if isinstance(snaps_raw, Mapping):
                    for label, hist in snaps_raw.items():
                        if label not in WORKLOAD_LABELS or not isinstance(hist, list):
                            continue
                        validated = [
                            WorkloadProfile.from_dict(item).to_dict()
                            for item in hist[-self._max_snapshots_per_workload :]
                            if isinstance(item, Mapping)
                        ]
                        if validated:
                            self._trusted_snapshots[label] = validated
                if isinstance(frozen_raw, Mapping):
                    for label, fdata in frozen_raw.items():
                        if label in WORKLOAD_LABELS and isinstance(fdata, Mapping):
                            self._frozen_workloads[label] = {
                                "frozen_at": str(fdata.get("frozen_at", _utc_now())),
                                "drifted_metrics": [str(m) for m in fdata.get("drifted_metrics", [])],
                                "sample_count": int(fdata.get("sample_count", 0)),
                            }
                self._blocked_updates = int(raw.get("blocked_updates", 0))
                self._probationary_rejections = int(raw.get("probationary_rejections", 0))
            return True
        except (OSError, ValueError, TypeError) as exc:
            LOGGER.warning("Could not load workload profiles from %s: %s", self._path, exc)
            return False
