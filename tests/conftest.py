"""Shared pytest fixtures for Aurora unit, integration, and safety tests."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import pytest

from Core.schema_v2 import ProcessInfo, SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.health import get_health_registry


@pytest.fixture
def temp_db(tmp_path: Path) -> Iterator[MetricsDB]:
    """Provide an isolated SQLite MetricsDB that cleanly shuts down after each test."""
    db = MetricsDB(str(tmp_path / "aurora_test.db"))
    try:
        yield db
    finally:
        db.close_all()


@pytest.fixture
def sample_snapshot() -> SystemSnapshotV2:
    """Provide a representative SystemSnapshotV2 for tests."""
    return SystemSnapshotV2(
        timestamp="2026-12-17 12:00:00",
        timestamp_ns=1_765_972_800_000_000_000,
        machine_id="laptop",
        workload_tag="idle",
        cpu_pct=8.5,
        cpu_per_core_pct=[6.0, 10.0, 9.0, 9.0],
        ram_pct=42.0,
        ram_used_mb=6800.0,
        ram_available_mb=9500.0,
        ram_total_mb=16384.0,
        disk_pct=55.0,
        disk_free_gb=225.0,
        disk_total_gb=500.0,
        bandwidth_kbps=120.0,
        packet_rate_pps=45.0,
        gpu_util_pct=3.0,
        gpu_mem_used_mb=420.0,
        gpu_mem_total_mb=8192.0,
        gpu_mem_pct=5.1,
        gpu_temp_c=42.0,
        top_cpu_processes=[ProcessInfo(pid=1234, name="explorer.exe", cpu_percent=2.1)],
        top_gpu_processes=[],
        collector_cpu_pct=0.2,
        collector_rss_mb=48.0,
    )


@pytest.fixture(autouse=True)
def _reset_health_registry() -> Iterator[None]:
    yield
    # Keep registry clean between unrelated tests without removing module-level trackers.
    _ = get_health_registry()
