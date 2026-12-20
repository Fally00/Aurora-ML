"""Phase 1 stabilization tests: storage ownership, SQL validation, health, CLI."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest

from Core.schema_v2 import SystemSnapshotV2
from Data.eventlog_monitor import WindowsEventLogListener
from Data.file_monitor import FileMonitor, MonitorConfig
from Data.storage import MetricsDB, StorageClosedError, _validated_table
from aurora.health import HealthRegistry, HealthTracker


class TestValidatedTable:
    def test_accepts_valid_daily_table(self) -> None:
        assert _validated_table("metrics_20261217") == "metrics_20261217"

    @pytest.mark.parametrize(
        "bad_name",
        [
            "metrics_20261345",  # impossible month/day
            "metrics_2026121",   # too short
            "metrics_20261217; DROP TABLE alerts;--",
            "alerts",
            "",
            "metrics_abcdefgh",
        ],
    )
    def test_rejects_invalid_identifiers(self, bad_name: str) -> None:
        with pytest.raises(ValueError):
            _validated_table(bad_name)


class TestStorageOwnershipAndLifecycle:
    def test_worker_close_does_not_close_other_threads_or_db(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "ownership.db"))
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                with db.thread_connection():
                    db.insert(
                        SystemSnapshotV2(
                            timestamp=f"2026-12-17 12:00:0{idx}",
                            timestamp_ns=1_765_972_800_000_000_000 + idx,
                            machine_id="laptop",
                            cpu_pct=10.0 + idx,
                        )
                    )
            except BaseException as exc:
                errors.append(exc)

        # Open main thread connection first.
        assert db.count_snapshots() == 0
        assert db.open_connection_count == 1

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert not errors
        # Worker threads closed their own connections; only main thread remains open.
        assert db.open_connection_count == 1
        assert db.count_snapshots() == 4

        db.close_all()
        assert db.closed is True
        assert db.open_connection_count == 0
        with pytest.raises(StorageClosedError):
            db.count_snapshots()

    def test_close_all_cleans_up_leaked_thread_connections(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "leaked.db"))

        def sloppy_worker() -> None:
            # Intentionally forgets to call db.close()
            db.count_alerts()

        t = threading.Thread(target=sloppy_worker)
        t.start()
        t.join(timeout=5.0)
        assert db.open_connection_count == 1

        db.close_all()
        assert db.open_connection_count == 0
        assert db.closed is True


class TestComponentHealthAndEventLogPublicApi:
    def test_health_tracker_detects_staleness(self) -> None:
        tracker = HealthTracker("test_sensor")
        tracker.record_success()
        snap = tracker.snapshot(stale_after_seconds=60.0)
        assert snap.state == "healthy"
        assert snap.is_stale(10.0, now=(snap.last_success_monotonic or 0.0) + 15.0) is True

        stale_snap = tracker.snapshot(stale_after_seconds=-1.0)
        assert stale_snap.state == "degraded"
        assert stale_snap.details.get("stale") is True

    def test_health_registry_overall_state(self) -> None:
        reg = HealthRegistry()
        a = reg.get("a")
        b = reg.get("b")
        a.record_success()
        b.record_success()
        assert reg.overall_state() == "healthy"
        b.record_degraded("sensor offline")
        assert reg.overall_state() == "degraded"
        a.record_error(RuntimeError("boom"), fatal=True)
        assert reg.overall_state() == "failed"

    def test_eventlog_is_active_public_property_and_health(self) -> None:
        class DeadThread:
            def is_alive(self) -> bool:
                return False

        class AliveThread:
            def is_alive(self) -> bool:
                return True

        listener = WindowsEventLogListener(lambda _e: True, platform_name="nt", is_admin=lambda: True)
        assert listener.is_active is False
        listener._threads.append(AliveThread())  # type: ignore[arg-type]
        assert listener.is_active is True

        # Dead sensor must not report active or healthy.
        listener._threads = [DeadThread()]  # type: ignore[list-item]
        assert listener.is_active is False

    def test_file_monitor_uses_public_is_active_and_exposes_health(self, tmp_path: Path) -> None:
        class FakeListener:
            is_active = True

            def start(self) -> bool:
                return True

            def stop(self, timeout: float = 2.0) -> None:
                self.is_active = False

        config = MonitorConfig(
            watch_roots=[str(tmp_path)],
            startup_roots=[],
            temp_roots=[],
            critical_paths=[],
            executable_extensions={".exe"},
            excluded_directory_names=set(),
            excluded_path_fragments=[],
        )
        db = MetricsDB(str(tmp_path / "fm.db"))
        try:
            monitor = FileMonitor(
                config,
                storage=db,
                observer_factory=None,
                event_log_listener=FakeListener(),
            )
            assert monitor.event_log_active is True
            assert monitor.is_active is False
            health = monitor.health
            assert health.name == "file_monitor"
            assert health.details["event_log_active"] is True
        finally:
            db.close_all()
