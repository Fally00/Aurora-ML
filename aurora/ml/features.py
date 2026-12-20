"""Versioned feature schema and deterministic extraction for Aurora ML models."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping

import numpy as np

from Core.schema_v2 import SystemSnapshotV2

FEATURE_SCHEMA_VERSION = "v1"

FEATURE_NAMES: tuple[str, ...] = (
    "cpu_pct",
    "cpu_delta",
    "cpu_rolling_mean",
    "cpu_rolling_std",
    "ram_pct",
    "ram_delta",
    "ram_rolling_mean",
    "disk_pct",
    "log_bandwidth_kbps",
    "log_packet_rate_pps",
    "bw_spike",
    "gpu_util_pct",
    "gpu_mem_pct",
    "gpu_present",
    "process_count",
    "external_conn_count",
)


def feature_schema_hash() -> str:
    """Stable SHA-256 fingerprint of the feature schema version and ordered names."""
    payload = f"{FEATURE_SCHEMA_VERSION}:" + ",".join(FEATURE_NAMES)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _safe_float(value: Any, default: float = 0.0, *, lo: float = -1e9, hi: float = 1e9) -> float:
    if value is None or value == "":
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return min(max(v, lo), hi)


def extract_feature_vector(
    snapshot: SystemSnapshotV2,
    *,
    process_count: int = 0,
    external_conn_count: int = 0,
) -> np.ndarray:
    """Extract a fixed-length float64 feature vector from a live SystemSnapshotV2."""
    gpu_present = 1.0 if snapshot.gpu_util_pct is not None else 0.0
    bw = max(0.0, _safe_float(snapshot.bandwidth_kbps))
    pps = max(0.0, _safe_float(snapshot.packet_rate_pps))
    proc_cnt = process_count if process_count > 0 else len(snapshot.top_cpu_processes)

    values = [
        _safe_float(snapshot.cpu_pct, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.cpu_delta, 0.0, lo=-100.0, hi=100.0),
        _safe_float(snapshot.cpu_rolling_mean, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.cpu_rolling_std, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.ram_pct, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.ram_delta, 0.0, lo=-100.0, hi=100.0),
        _safe_float(snapshot.ram_rolling_mean, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.disk_pct, 0.0, lo=0.0, hi=100.0),
        math.log1p(bw),
        math.log1p(pps),
        _safe_float(snapshot.bw_spike, 1.0, lo=0.0, hi=20.0),
        _safe_float(snapshot.gpu_util_pct, 0.0, lo=0.0, hi=100.0),
        _safe_float(snapshot.gpu_mem_pct, 0.0, lo=0.0, hi=100.0),
        gpu_present,
        float(max(0, proc_cnt)),
        float(max(0, external_conn_count)),
    ]
    return np.asarray(values, dtype=np.float64)


def extract_from_row(row: Mapping[str, Any]) -> np.ndarray:
    """Extract the v1 feature vector from a SQLite row or CSV dictionary."""
    gpu_raw = row.get("gpu_util_pct")
    gpu_present = 1.0 if gpu_raw is not None and gpu_raw != "" and math.isfinite(_safe_float(gpu_raw, float("nan"))) else 0.0
    bw = max(0.0, _safe_float(row.get("bandwidth_kbps", row.get("network_kbps", 0.0))))
    pps = max(0.0, _safe_float(row.get("packet_rate_pps", 0.0)))

    values = [
        _safe_float(row.get("cpu_pct", row.get("cpu_mean", 0.0)), 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("cpu_delta", 0.0), 0.0, lo=-100.0, hi=100.0),
        _safe_float(row.get("cpu_rolling_mean", row.get("cpu_mean", 0.0)), 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("cpu_rolling_std", row.get("cpu_std", 0.0)), 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("ram_pct", 0.0), 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("ram_delta", 0.0), 0.0, lo=-100.0, hi=100.0),
        _safe_float(row.get("ram_rolling_mean", row.get("ram_pct", 0.0)), 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("disk_pct", 0.0), 0.0, lo=0.0, hi=100.0),
        math.log1p(bw),
        math.log1p(pps),
        _safe_float(row.get("bw_spike", 1.0), 1.0, lo=0.0, hi=20.0),
        _safe_float(gpu_raw, 0.0, lo=0.0, hi=100.0),
        _safe_float(row.get("gpu_mem_pct", 0.0), 0.0, lo=0.0, hi=100.0),
        gpu_present,
        _safe_float(row.get("process_count", 0.0), 0.0, lo=0.0, hi=5000.0),
        _safe_float(row.get("external_conn_count", 0.0), 0.0, lo=0.0, hi=5000.0),
    ]
    return np.asarray(values, dtype=np.float64)
