"""Reproducible, leakage-free training pipeline for Aurora local ML models."""

from __future__ import annotations

import csv
import hashlib
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from Core.schema_v2 import SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.ml.features import FEATURE_NAMES, extract_feature_vector, extract_from_row
from aurora.ml.models import IsolationForestModel, SoftmaxWorkloadModel
from aurora.ml.registry import ModelManifest, ModelRegistry
from aurora.workload.classifier import WORKLOAD_LABELS

LOGGER = logging.getLogger(__name__)


@dataclass
class TrainingReport:
    """Evaluation and provenance summary emitted after training."""

    model_name: str
    version: str
    model_type: str
    dataset_rows: int
    train_rows: int
    val_rows: int
    test_rows: int
    purge_gap_rows: int
    metrics: dict[str, Any] = field(default_factory=dict)
    manifest: Optional[ModelManifest] = None


def chronological_purged_split(
    n_rows: int,
    *,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    purge_gap: int = 5,
) -> tuple[slice, slice, slice]:
    """Chronological train/val/test split with purge gaps to prevent rolling-window leakage."""
    if n_rows < 30:
        raise ValueError(f"Need at least 30 samples for a purged train/val/test split, got {n_rows}")
    gap = min(max(0, purge_gap), max(0, (n_rows - 24) // 4))
    usable = n_rows - 2 * gap
    n_train = max(16, int(usable * train_frac))
    n_val = max(4, int(usable * val_frac))
    n_test = usable - n_train - n_val
    if n_test < 4:
        n_train = max(16, usable - 8)
        n_val = 4
    train_sl = slice(0, n_train)
    val_start = n_train + gap
    val_sl = slice(val_start, val_start + n_val)
    test_start = val_start + n_val + gap
    test_sl = slice(test_start, n_rows)
    return train_sl, val_sl, test_sl


def _dataset_fingerprint(X: np.ndarray, labels: Sequence[str]) -> str:
    h = hashlib.sha256()
    h.update(str(X.shape).encode("utf-8"))
    h.update(np.round(X, 4).tobytes())
    h.update(",".join(labels[:500]).encode("utf-8"))
    return h.hexdigest()


def _validate_matrix(X: np.ndarray) -> None:
    if X.ndim != 2 or X.shape[1] != len(FEATURE_NAMES):
        raise ValueError(f"Invalid feature matrix shape {X.shape}")
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix contains NaN or Inf values")


def load_snapshots_from_db(
    db: MetricsDB,
    *,
    limit: int = 50_000,
    exclude_alert_windows: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Load chronological snapshots from SQLite, excluding suspicious alert windows if requested."""
    snaps: list[SystemSnapshotV2] = list(reversed(db.query(limit=limit)))
    if not snaps:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64), []

    excluded_timestamps: set[str] = set()
    if exclude_alert_windows:
        for alert in db.get_alerts(limit=1000):
            if alert.severity in {"warning", "critical"} and not alert.marked_normal:
                # Exclude the minute bucket around unapproved warning/critical alerts.
                excluded_timestamps.add(alert.timestamp[:16].replace("T", " "))

    rows: list[np.ndarray] = []
    labels: list[str] = []
    for snap in snaps:
        if excluded_timestamps and snap.timestamp[:16] in excluded_timestamps:
            continue
        rows.append(extract_feature_vector(snap))
        labels.append(snap.workload_tag or "idle")

    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64), []
    return np.vstack(rows), labels


def load_rows_from_csv(csv_path: str | Path, *, limit: Optional[int] = None) -> tuple[np.ndarray, list[str]]:
    """Load chronological feature rows and labels from a preprocessed CSV file."""
    rows: list[np.ndarray] = []
    labels: list[str] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for idx, record in enumerate(reader):
            if limit is not None and idx >= limit:
                break
            rows.append(extract_from_row(record))
            raw_label = str(
                record.get("workload_tag")
                or record.get("label_family")
                or record.get("label")
                or "unknown"
            ).strip().lower()
            raw_label = raw_label.removeprefix("workload_")
            labels.append(raw_label if raw_label in WORKLOAD_LABELS else "unknown")
    if not rows:
        return np.empty((0, len(FEATURE_NAMES)), dtype=np.float64), []
    return np.vstack(rows), labels


def train_anomaly_model(
    X: np.ndarray,
    *,
    registry: ModelRegistry,
    model_name: str = "anomaly_global",
    workload: str = "global",
    n_estimators: int = 64,
    max_samples: int = 256,
    seed: int = 42,
    purge_gap: int = 5,
    version: Optional[str] = None,
) -> TrainingReport:
    """Train, calibrate on validation, evaluate on held-out test, and publish IsolationForest."""
    _validate_matrix(X)
    train_sl, val_sl, test_sl = chronological_purged_split(X.shape[0], purge_gap=purge_gap)
    X_train, X_val, X_test = X[train_sl], X[val_sl], X[test_sl]

    model = IsolationForestModel(
        n_estimators=n_estimators,
        max_samples=min(max_samples, X_train.shape[0]),
        seed=seed,
        workload=workload,
    ).fit(X_train)
    threshold = model.calibrate_threshold(X_val, quantile=0.99)

    val_scores = model.score_samples(X_val)
    test_scores = model.score_samples(X_test)
    metrics = {
        "threshold": round(threshold, 4),
        "val_p50": round(float(np.quantile(val_scores, 0.50)), 4),
        "val_p95": round(float(np.quantile(val_scores, 0.95)), 4),
        "val_p99": round(float(np.quantile(val_scores, 0.99)), 4),
        "test_p50": round(float(np.quantile(test_scores, 0.50)), 4),
        "test_p95": round(float(np.quantile(test_scores, 0.95)), 4),
        "test_benign_fpr": round(float(np.mean(test_scores >= threshold)), 4),
        "train_rows": int(X_train.shape[0]),
        "val_rows": int(X_val.shape[0]),
        "test_rows": int(X_test.shape[0]),
    }

    manifest = registry.save(
        model_name,
        model,
        version=version,
        dataset_fingerprint=_dataset_fingerprint(X, [workload]),
        split_policy=f"chronological_70_15_15_purge_{purge_gap}",
        metrics=metrics,
        activate=True,
    )
    return TrainingReport(
        model_name=model_name,
        version=manifest.version,
        model_type=model.model_type,
        dataset_rows=int(X.shape[0]),
        train_rows=int(X_train.shape[0]),
        val_rows=int(X_val.shape[0]),
        test_rows=int(X_test.shape[0]),
        purge_gap_rows=purge_gap,
        metrics=metrics,
        manifest=manifest,
    )


def _macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    classes = sorted(set(y_true))
    if not classes:
        return 0.0
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == cls and yp != cls)
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return sum(f1s) / len(f1s)


def train_workload_model(
    X: np.ndarray,
    labels: Sequence[str],
    *,
    registry: ModelRegistry,
    model_name: str = "workload_classifier",
    seed: int = 42,
    purge_gap: int = 5,
    version: Optional[str] = None,
) -> TrainingReport:
    """Train, validate, test, and publish a SoftmaxWorkloadModel without data leakage.

    Splits chronologically *within each workload class* with a purge gap so every
    present class is evaluated on strictly future held-out observations.
    """
    _validate_matrix(X)
    if X.shape[0] != len(labels):
        raise ValueError("X and labels length mismatch")

    by_class: dict[str, list[int]] = {}
    for idx, lbl in enumerate(labels):
        if lbl == "unknown":
            continue
        by_class.setdefault(lbl, []).append(idx)

    eligible = {lbl: idxs for lbl, idxs in by_class.items() if len(idxs) >= 15}
    if len(eligible) < 2:
        raise ValueError(
            f"Need >= 2 workload classes with >= 15 samples each; found { {k: len(v) for k, v in by_class.items()} }"
        )

    train_idx: list[int] = []
    val_idx: list[int] = []
    test_idx: list[int] = []
    for idxs in eligible.values():
        n = len(idxs)
        gap = min(purge_gap, max(0, (n - 10) // 4))
        usable = n - 2 * gap
        n_tr = max(6, int(usable * 0.70))
        n_va = max(2, int(usable * 0.15))
        train_idx.extend(idxs[:n_tr])
        val_idx.extend(idxs[n_tr + gap : n_tr + gap + n_va])
        test_idx.extend(idxs[n_tr + gap + n_va + gap :])

    X_train, y_train = X[train_idx], [labels[i] for i in train_idx]
    X_val, y_val = X[val_idx], [labels[i] for i in val_idx]
    X_test, y_test = X[test_idx], [labels[i] for i in test_idx]

    model = SoftmaxWorkloadModel(classes=tuple(sorted(eligible)), seed=seed).fit(
        X_train, y_train, X_val=X_val, y_val=y_val
    )

    val_pred = model.predict_batch(X_val)
    test_pred = model.predict_batch(X_test)
    val_acc = sum(a == b for a, b in zip(y_val, val_pred, strict=True)) / max(len(y_val), 1)
    test_acc = sum(a == b for a, b in zip(y_test, test_pred, strict=True)) / max(len(y_test), 1)
    test_f1 = _macro_f1(y_test, test_pred)

    metrics = {
        "classes": sorted(eligible),
        "val_accuracy": round(val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(test_f1, 4),
        "train_rows": len(train_idx),
        "val_rows": len(val_idx),
        "test_rows": len(test_idx),
    }

    manifest = registry.save(
        model_name,
        model,
        version=version,
        dataset_fingerprint=_dataset_fingerprint(X, labels),
        split_policy=f"per_class_chronological_70_15_15_purge_{purge_gap}",
        metrics=metrics,
        activate=True,
    )
    return TrainingReport(
        model_name=model_name,
        version=manifest.version,
        model_type=model.model_type,
        dataset_rows=len(train_idx) + len(val_idx) + len(test_idx),
        train_rows=len(train_idx),
        val_rows=len(val_idx),
        test_rows=len(test_idx),
        purge_gap_rows=purge_gap,
        metrics=metrics,
        manifest=manifest,
    )
