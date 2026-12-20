"""Phase 2 tests: telemetry trackers, workload classification, and per-workload baselines."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from Core.schema_v2 import ProcessInfo, SystemSnapshotV2
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkTracker
from aurora.telemetry.process_tracker import ProcessRecord, ProcessTracker
from aurora.workload.classifier import WorkloadEngine
from aurora.workload.profiles import WorkloadProfileStore


def _snap(
    *,
    cpu: float = 5.0,
    ram: float = 35.0,
    bw: float = 20.0,
    pps: float = 10.0,
    gpu: float | None = 2.0,
    vram_mb: float | None = 200.0,
    top_cpu: list[ProcessInfo] | None = None,
) -> SystemSnapshotV2:
    return SystemSnapshotV2(
        timestamp="2026-12-17 12:00:00",
        cpu_pct=cpu,
        ram_pct=ram,
        disk_pct=50.0,
        bandwidth_kbps=bw,
        packet_rate_pps=pps,
        gpu_util_pct=gpu,
        gpu_mem_used_mb=vram_mb,
        gpu_mem_total_mb=8192.0 if vram_mb is not None else None,
        top_cpu_processes=top_cpu or [],
    )


class TestProcessTracker:
    def test_tracks_lifecycle_ancestry_and_exe_hash(self, tmp_path: Path) -> None:
        exe = tmp_path / "demo.exe"
        exe.write_bytes(b"MZ_FAKE_BINARY_CONTENT")
        expected_sha = hashlib.sha256(b"MZ_FAKE_BINARY_CONTENT").hexdigest()

        snapshots = [
            [ProcessRecord(pid=10, ppid=4, name="explorer.exe")],
            [
                ProcessRecord(pid=10, ppid=4, name="explorer.exe"),
                ProcessRecord(pid=20, ppid=10, name="demo.exe", exe_path=str(exe), create_time=100.0),
            ],
            [ProcessRecord(pid=10, ppid=4, name="explorer.exe")],
        ]
        idx = {"n": 0}

        def enumerator() -> list[ProcessRecord]:
            batch = snapshots[idx["n"]]
            idx["n"] += 1
            return batch

        tracker = ProcessTracker(process_enumerator=enumerator)
        active0, ev0 = tracker.poll()
        assert len(active0) == 1
        assert ev0 == []  # initial poll populates baseline without emitting synthetic starts

        active1, ev1 = tracker.poll()
        assert len(ev1) == 1
        assert ev1[0].kind == "started"
        assert ev1[0].record.pid == 20
        assert ev1[0].record.parent_name == "explorer.exe"
        assert ev1[0].record.ancestry == ["explorer.exe"]
        assert ev1[0].record.exe_sha256 == expected_sha

        _, ev2 = tracker.poll()
        assert len(ev2) == 1
        assert ev2[0].kind == "terminated"
        assert ev2[0].record.pid == 20
        assert tracker.health.state == "healthy"


class TestNetworkTracker:
    def test_tracks_connection_open_duration_and_close(self) -> None:
        c1 = ConnectionRecord(
            pid=200,
            process_name="demo.exe",
            protocol="tcp",
            local_addr="192.168.1.5",
            local_port=51000,
            remote_addr="93.184.216.34",
            remote_port=443,
            status="ESTABLISHED",
            first_seen=0.0,
            last_seen=0.0,
            is_private_remote=False,
            is_loopback=False,
        )
        batches = [[], [c1], []]
        step = {"n": 0}

        def enum_fn() -> list[ConnectionRecord]:
            b = batches[step["n"]]
            step["n"] += 1
            return b

        tracker = NetworkTracker(connection_enumerator=enum_fn)
        tracker.poll()
        active, opened = tracker.poll()
        assert len(active) == 1
        assert active[0].is_outbound_external is True
        assert len(opened) == 1 and opened[0].kind == "opened"

        _, closed = tracker.poll()
        assert len(closed) == 1 and closed[0].kind == "closed"
        assert tracker.health.state == "healthy"


class TestWorkloadClassifier:
    def test_distinguishes_all_workloads_and_abstains_on_ambiguity(self) -> None:
        engine = WorkloadEngine(dwell_samples=1)

        # Idle has explicit positive quietness signal
        res = engine.classify(_snap(cpu=3.0, bw=10.0, gpu=1.0))
        assert res.label == "idle"
        assert res.confidence >= 0.6

        # Compile with compiler process
        res = engine.classify(
            _snap(cpu=62.0, bw=40.0, gpu=2.0),
            processes=[ProcessRecord(pid=1, ppid=0, name="cl.exe", cpu_percent=45.0)],
        )
        assert res.label == "compile"
        assert res.transition is not None
        assert res.transition.from_label == "idle"

        # Gaming with GPU + VRAM + game hint
        res = engine.classify(
            _snap(cpu=48.0, bw=180.0, gpu=82.0, vram_mb=4200.0),
            processes=[ProcessRecord(pid=2, ppid=0, name="cyberpunk2077.exe", cpu_percent=30.0)],
        )
        assert res.label == "gaming"

        # Browsing with browser activity
        res = engine.classify(
            _snap(cpu=18.0, bw=1400.0, gpu=8.0, vram_mb=300.0),
            processes=[ProcessRecord(pid=3, ppid=0, name="msedge.exe", cpu_percent=12.0)],
        )
        assert res.label == "browsing"

        # Stress benchmark
        res = engine.classify(
            _snap(cpu=98.0, ram=82.0, bw=5.0, gpu=5.0),
            processes=[ProcessRecord(pid=4, ppid=0, name="prime95.exe", cpu_percent=95.0)],
        )
        assert res.label == "stress"

        # Ambiguous moderate load with no known workload process -> unknown
        fresh = WorkloadEngine(dwell_samples=1)
        res = fresh.classify(_snap(cpu=28.0, ram=50.0, bw=90.0, gpu=12.0))
        assert res.label == "unknown"

    def test_manual_override_preserves_inferred_label(self) -> None:
        engine = WorkloadEngine(dwell_samples=1)
        engine.set_manual_override("gaming")
        res = engine.classify(_snap(cpu=2.0, bw=5.0, gpu=0.0))
        assert res.label == "gaming"
        assert res.source == "manual"
        assert res.inferred_label == "idle"


class TestWorkloadProfileStore:
    def test_contextual_evaluation_and_anti_poisoning_and_persistence(self, tmp_path: Path) -> None:
        path = tmp_path / "profiles.json"
        store = WorkloadProfileStore(path, maturity_samples=20)

        # Learn normal idle (CPU ~5%) and normal compile (CPU ~75%)
        for i in range(25):
            assert store.update(
                "idle",
                {"cpu_pct": 5.0 + (i % 3), "ram_pct": 40.0, "bandwidth_kbps": 30.0},
                process_names=["explorer.exe", "svchost.exe"],
                confidence=0.9,
                trusted=True,
            )
            assert store.update(
                "compile",
                {"cpu_pct": 75.0 + (i % 5), "ram_pct": 62.0, "bandwidth_kbps": 40.0},
                process_names=["cl.exe", "msbuild.exe"],
                confidence=0.9,
                trusted=True,
            )

        # Untrusted sample must be rejected (anti-poisoning)
        assert not store.update(
            "idle",
            {"cpu_pct": 99.0, "ram_pct": 95.0},
            process_names=["cryptominer.exe"],
            confidence=0.95,
            trusted=False,
        )
        assert store.blocked_updates == 1
        assert "cryptominer.exe" not in store.get_profile("idle").known_processes

        # High CPU during compile is NORMAL; same high CPU during idle is ANOMALOUS!
        dev_compile = store.evaluate("compile", {"cpu_pct": 80.0, "ram_pct": 64.0}, active_heavy_processes=["cl.exe"])
        dev_idle = store.evaluate("idle", {"cpu_pct": 80.0, "ram_pct": 64.0}, active_heavy_processes=["weird.exe"])
        assert dev_compile.is_mature is True
        assert dev_compile.overall_score < 0.25
        assert dev_idle.overall_score > 0.7
        assert dev_idle.violated_metrics
        assert "weird.exe" in dev_idle.unfamiliar_processes

        # Persistence round-trip
        store.save()
        reloaded = WorkloadProfileStore(path, maturity_samples=20)
        assert reloaded.get_profile("idle").sample_count == 25
        assert reloaded.blocked_updates == 1
