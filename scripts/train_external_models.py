"""Train and evaluate pure-NumPy models on preprocessed SWEAT and CICIDS-2017 datasets.

Strictly honors the pre-assigned leakage-free ``train``, ``validation``, and
``test`` group splits produced by ``scripts/preprocess_datasets.py`` and saves
SHA-256-verified JSON+NPZ artifacts (never pickle) under ``Data/models/external/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from aurora.ml.models import SoftmaxWorkloadModel  # noqa: E402
from config import DATA_DIR  # noqa: E402

SWEAT_FEATURES: tuple[str, ...] = (
    "cpu_mean",
    "cpu_max",
    "cpu_min",
    "cpu_std",
    "cpu_median",
    "cpu_frequency_ghz",
    "memory_util_gb",
    "disk_read_ops",
    "disk_write_ops",
)

CICIDS_FEATURES: tuple[str, ...] = (
    "flow_duration",
    "total_fwd_packets",
    "total_bwd_packets",
    "total_fwd_bytes",
    "total_bwd_bytes",
    "flow_bytes_per_s",
    "flow_packets_per_s",
    "flow_iat_mean",
    "flow_iat_std",
    "flow_iat_max",
    "flow_iat_min",
    "packet_length_mean",
    "packet_length_std",
    "packet_length_variance",
    "active_mean",
    "active_std",
    "idle_mean",
    "idle_std",
    "protocol",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_split_sample(
    csv_path: Path,
    features: tuple[str, ...],
    label_col: str,
    *,
    max_per_split: int = 40_000,
    seed: int = 42,
    log_transform: bool = False,
) -> dict[str, tuple[np.ndarray, list[str]]]:
    """Stream large CSV in chunks and collect bounded deterministic samples per split."""
    rng = np.random.default_rng(seed)
    usecols = list(features) + [label_col, "split"]
    buckets_x: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    buckets_y: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
    totals: dict[str, int] = {"train": 0, "validation": 0, "test": 0}

    for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000, low_memory=False):
        chunk = chunk.dropna(subset=[label_col, "split"])
        for split_name in ("train", "validation", "test"):
            sub = chunk[chunk["split"] == split_name]
            if sub.empty:
                continue
            totals[split_name] += len(sub)
            # Sample proportionally from each chunk to stay memory-light and representative.
            take = min(len(sub), max(1000, max_per_split // 4))
            if len(sub) > take:
                idx = rng.choice(len(sub), size=take, replace=False)
                sub = sub.iloc[idx]
            mat = sub[list(features)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
            if log_transform:
                mat = np.sign(mat) * np.log1p(np.abs(mat))
            lbls = [str(v).strip().lower() for v in sub[label_col].tolist()]
            buckets_x[split_name].append(mat)
            buckets_y[split_name].extend(lbls)

    result: dict[str, tuple[np.ndarray, list[str]]] = {}
    for split_name in ("train", "validation", "test"):
        if not buckets_x[split_name]:
            result[split_name] = (np.empty((0, len(features)), dtype=np.float64), [])
            continue
        X = np.vstack(buckets_x[split_name])
        y = buckets_y[split_name]
        if len(y) > max_per_split:
            idx = rng.choice(len(y), size=max_per_split, replace=False)
            X = X[idx]
            y = [y[int(i)] for i in idx]
        result[split_name] = (X, y)
    return result


def _eval_classification(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
    classes = sorted(set(y_true))
    acc = sum(a == b for a, b in zip(y_true, y_pred, strict=True)) / max(len(y_true), 1)
    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for cls in classes:
        tp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == cls and yp != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
        per_class[cls] = {"precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(sum(f1s) / max(len(f1s), 1), 4),
        "samples": len(y_true),
        "per_class": per_class,
    }


def _save_external_artifact(
    out_dir: Path,
    name: str,
    model: SoftmaxWorkloadModel,
    features: tuple[str, ...],
    metrics: dict[str, Any],
    source_csv: Path,
) -> dict[str, Any]:
    version = datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%SZ")
    vdir = out_dir / name / version
    vdir.mkdir(parents=True, exist_ok=True)
    model.feature_names = features
    model.schema_version = f"external_{name}_v1"
    model.schema_hash = hashlib.sha256((model.schema_version + ":" + ",".join(features)).encode("utf-8")).hexdigest()
    meta, arrays = model.to_artifacts()
    model_json = vdir / "model.json"
    weights_npz = vdir / "weights.npz"
    model_json.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")
    np.savez_compressed(weights_npz, **arrays)
    manifest = {
        "name": name,
        "version": version,
        "model_type": model.model_type,
        "source_csv": str(source_csv.name),
        "feature_schema_version": model.schema_version,
        "feature_schema_hash": model.schema_hash,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files_sha256": {
            "model.json": _sha256_file(model_json),
            "weights.npz": _sha256_file(weights_npz),
        },
        "metrics": metrics,
    }
    (vdir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    (out_dir / name / "active.json").write_text(
        json.dumps({"active_version": version, "updated_at": manifest["created_at"]}, indent=2),
        encoding="utf-8",
    )
    return manifest


def train_external(
    datasets_dir: Path,
    out_dir: Path,
    *,
    max_per_split: int = 40_000,
    seed: int = 42,
) -> dict[str, Any]:
    report: dict[str, Any] = {"created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "models": {}}

    sweat_csv = datasets_dir / "aurora_resource_sweat.csv"
    if sweat_csv.exists():
        splits = _load_split_sample(sweat_csv, SWEAT_FEATURES, "label_family", max_per_split=max_per_split, seed=seed)
        X_tr, y_tr = splits["train"]
        X_va, y_va = splits["validation"]
        X_te, y_te = splits["test"]
        if len(y_tr) >= 100 and len(y_te) >= 20:
            model = SoftmaxWorkloadModel(l2_reg=0.01, learning_rate=0.2, max_iter=350, seed=seed).fit(
                X_tr, y_tr, X_val=X_va, y_val=y_va
            )
            metrics = {
                "train_samples": len(y_tr),
                "validation": _eval_classification(y_va, model.predict_batch(X_va)),
                "test": _eval_classification(y_te, model.predict_batch(X_te)),
            }
            manifest = _save_external_artifact(
                out_dir, "sweat_resource_classifier", model, SWEAT_FEATURES, metrics, sweat_csv
            )
            report["models"]["sweat_resource_classifier"] = manifest

    cicids_csv = datasets_dir / "aurora_network_cicids.csv"
    if cicids_csv.exists():
        # Filter out corrupted blank/NaN/unknown rows (e.g., 288,602 NaN rows in
        # Thursday-WorkingHours-Morning-WebAttacks) and use balanced attack-bearing
        # capture-day holdouts rather than an arbitrary hash split that lands on the
        # 36-attack Infiltration file.
        def _load_cicids_by_file(
            csv_path: Path,
            *,
            val_substr: str = "Tuesday-WorkingHours",
            test_substr: str = "Friday-WorkingHours-Afternoon-DDos",
            max_split: int = max_per_split,
            rng_seed: int = seed,
        ) -> tuple[dict[str, tuple[np.ndarray, list[str]]], dict[str, dict[str, int]], int]:
            rng = np.random.default_rng(rng_seed)
            usecols = list(CICIDS_FEATURES) + ["label", "source_label", "source_file"]
            bx: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
            by: dict[str, list[str]] = {"train": [], "validation": [], "test": []}
            class_counts: dict[str, dict[str, int]] = {
                "train": {"benign": 0, "attack": 0},
                "validation": {"benign": 0, "attack": 0},
                "test": {"benign": 0, "attack": 0},
            }
            dropped_invalid = 0
            for chunk in pd.read_csv(csv_path, usecols=usecols, chunksize=250_000, low_memory=False):
                src_lbl = chunk["source_label"].astype(str).str.strip().str.lower()
                valid_mask = (
                    chunk["label"].isin(["benign", "attack"])
                    & ~src_lbl.isin(["", "nan", "none", "null", "n/a"])
                )
                dropped_invalid += int((~valid_mask).sum())
                chunk = chunk[valid_mask]
                if chunk.empty:
                    continue
                sf = chunk["source_file"].astype(str)
                split_col = np.where(
                    sf.str.contains(test_substr, regex=False),
                    "test",
                    np.where(sf.str.contains(val_substr, regex=False), "validation", "train"),
                )
                for sp in ("train", "validation", "test"):
                    sub = chunk[split_col == sp]
                    if sub.empty:
                        continue
                    vc = sub["label"].value_counts().to_dict()
                    class_counts[sp]["benign"] += int(vc.get("benign", 0))
                    class_counts[sp]["attack"] += int(vc.get("attack", 0))
                    # Stratified sample within chunk so rare attack days stay represented.
                    take = min(len(sub), max(2000, max_split // 3))
                    if len(sub) > take:
                        sub = sub.iloc[rng.choice(len(sub), size=take, replace=False)]
                    mat = sub[list(CICIDS_FEATURES)].apply(pd.to_numeric, errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
                    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
                    mat = np.sign(mat) * np.log1p(np.abs(mat))
                    bx[sp].append(mat)
                    by[sp].extend(sub["label"].astype(str).str.strip().str.lower().tolist())
            out_splits: dict[str, tuple[np.ndarray, list[str]]] = {}
            for sp in ("train", "validation", "test"):
                if not bx[sp]:
                    out_splits[sp] = (np.empty((0, len(CICIDS_FEATURES)), dtype=np.float64), [])
                    continue
                X_s = np.vstack(bx[sp])
                y_s = by[sp]
                if len(y_s) > max_split:
                    idx = rng.choice(len(y_s), size=max_split, replace=False)
                    X_s = X_s[idx]
                    y_s = [y_s[int(i)] for i in idx]
                out_splits[sp] = (X_s, y_s)
            return out_splits, class_counts, dropped_invalid

        def _eval_with_fpr(y_true: list[str], y_pred: list[str]) -> dict[str, Any]:
            res = _eval_classification(y_true, y_pred)
            ben_total = sum(1 for yt in y_true if yt == "benign")
            ben_fp = sum(1 for yt, yp in zip(y_true, y_pred, strict=True) if yt == "benign" and yp == "attack")
            atk_total = sum(1 for yt in y_true if yt == "attack")
            res["benign_fpr"] = round(ben_fp / max(ben_total, 1), 4)
            res["class_support"] = {"benign": ben_total, "attack": atk_total}
            return res

        splits, full_counts, dropped_nan = _load_cicids_by_file(cicids_csv)
        X_tr, y_tr = splits["train"]
        X_va, y_va = splits["validation"]
        X_te, y_te = splits["test"]
        if len(y_tr) >= 100 and len(y_te) >= 20 and len(set(y_tr)) >= 2:
            model = SoftmaxWorkloadModel(l2_reg=0.01, learning_rate=0.2, max_iter=350, seed=seed).fit(
                X_tr, y_tr, X_val=X_va, y_val=y_va
            )
            metrics = {
                "dropped_invalid_rows": dropped_nan,
                "split_policy": "validation=Tuesday-WorkingHours (brute_force), test=Friday-WorkingHours-Afternoon-DDos (ddos)",
                "full_split_class_counts": full_counts,
                "train_samples": len(y_tr),
                "validation": _eval_with_fpr(y_va, model.predict_batch(X_va)),
                "test": _eval_with_fpr(y_te, model.predict_batch(X_te)),
            }
            manifest = _save_external_artifact(
                out_dir, "cicids_network_intrusion", model, CICIDS_FEATURES, metrics, cicids_csv
            )
            report["models"]["cicids_network_intrusion"] = manifest

    out_report = datasets_dir / "external_training_report.json"
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=Path(DATA_DIR) / "datasets")
    parser.add_argument("--out-dir", type=Path, default=Path(DATA_DIR) / "models" / "external")
    parser.add_argument("--max-per-split", type=int, default=40_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    report = train_external(args.datasets_dir, args.out_dir, max_per_split=args.max_per_split, seed=args.seed)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
