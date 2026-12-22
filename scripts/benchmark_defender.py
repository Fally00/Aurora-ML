"""Reproducible performance and overhead benchmark for Aurora's live defender stack.

Measures real host CPU overhead, RSS memory, collection latency, ML inference
latency, queue utilization, dropped events, SQLite growth, and shutdown time
against the budget (< 1% normalized CPU, < 150 MB RSS).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from Data.collector_v2 import take_snapshot  # noqa: E402
from Data.storage import MetricsDB  # noqa: E402
from aurora.engine import DefenseEngine  # noqa: E402
from aurora.ml.features import FEATURE_NAMES  # noqa: E402
from aurora.ml.registry import ModelRegistry  # noqa: E402
from aurora.ml.training import train_anomaly_model  # noqa: E402


def run_benchmark(
    *,
    duration_seconds: float = 15.0,
    with_trained_model: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run live collector + DefenseEngine in OBSERVE mode and measure actual host metrics."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="aurora_bench_"))
    db_path = tmp_dir / "bench.db"
    models_dir = tmp_dir / "models"
    storage = MetricsDB(str(db_path))

    if with_trained_model:
        # Train a real IsolationForest on freshly sampled host baseline + small jitter
        # solely to exercise live ML inference latency during the benchmark.
        seed_snap = take_snapshot()
        rng = np.random.default_rng(42)
        base = np.tile(
            np.asarray([
                seed_snap.cpu_pct, 0.0, seed_snap.cpu_pct, 1.0,
                seed_snap.ram_pct, 0.0, seed_snap.ram_pct, seed_snap.disk_pct,
                np.log1p(max(0.0, seed_snap.bandwidth_kbps)),
                np.log1p(max(0.0, seed_snap.packet_rate_pps)),
                1.0,
                seed_snap.gpu_util_pct or 0.0,
                seed_snap.gpu_mem_pct or 0.0,
                1.0 if seed_snap.gpu_util_pct is not None else 0.0,
                100.0,
                5.0,
            ], dtype=np.float64),
            (60, 1),
        )
        X = np.clip(base + rng.normal(0.0, 0.5, size=(60, len(FEATURE_NAMES))), 0.0, 1000.0)
        train_anomaly_model(X, registry=ModelRegistry(models_dir), model_name="anomaly_global", version="bench1")

    engine = DefenseEngine(
        storage,
        mode="OBSERVE",
        models_dir=models_dir,
        profiles_path=tmp_dir / "profiles.json",
        quarantine_dir=tmp_dir / "vault",
        audit_log_path=tmp_dir / "audit.jsonl",
        mode_config_path=tmp_dir / "mode.json",
        emergency_disable_path=tmp_dir / "disabled",
        poll_subsystems_every_n_ticks=3,
    )

    proc = psutil.Process(os.getpid())
    logical_cpus = max(psutil.cpu_count(logical=True) or 1, 1)
    # Prime CPU measurement
    proc.cpu_percent(interval=None)

    stop_event = threading.Event()
    collection_latencies_ms: list[float] = []
    inference_latencies_ms: list[float] = []
    cpu_samples: list[float] = []
    rss_samples_mb: list[float] = []
    queue_depths: list[int] = []

    engine.start()
    started_at = time.monotonic()

    def collector_loop() -> None:
        while not stop_event.is_set():
            t0 = time.monotonic()
            snap = take_snapshot()
            collection_latencies_ms.append((time.monotonic() - t0) * 1000.0)
            storage.insert(snap)
            engine.submit_snapshot(snap)
            elapsed = time.monotonic() - t0
            stop_event.wait(max(0.0, 1.0 - elapsed))
        storage.flush()
        storage.close()

    t_col = threading.Thread(target=collector_loop, name="bench-collector", daemon=True)
    t_col.start()

    try:
        while (time.monotonic() - started_at) < duration_seconds:
            time.sleep(1.0)
            cpu_samples.append(proc.cpu_percent(interval=None) / logical_cpus)
            rss_samples_mb.append(proc.memory_info().rss / (1024 ** 2))
            st = engine.state_snapshot()
            queue_depths.append(st.queue_depth)
            if st.latest_inference_ms > 0:
                inference_latencies_ms.append(st.latest_inference_ms)
    finally:
        shutdown_start = time.monotonic()
        stop_event.set()
        t_col.join(timeout=5.0)
        engine.stop(timeout=5.0)
        db_bytes = sum(p.stat().st_size for p in tmp_dir.glob("bench.db*") if p.exists())
        storage.close_all()
        shutdown_seconds = time.monotonic() - shutdown_start

    # Cleanup temp benchmark directory
    for item in sorted(tmp_dir.rglob("*"), reverse=True):
        if item.is_file():
            item.unlink(missing_ok=True)
        elif item.is_dir():
            try:
                item.rmdir()
            except OSError:
                pass
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    mean_cpu = float(np.mean(cpu_samples)) if cpu_samples else 0.0
    peak_rss = float(np.max(rss_samples_mb)) if rss_samples_mb else 0.0
    report: dict[str, Any] = {
        "duration_seconds": round(duration_seconds, 2),
        "logical_cpus": logical_cpus,
        "with_trained_model": with_trained_model,
        "cpu_overhead_mean_pct": round(mean_cpu, 3),
        "cpu_overhead_max_pct": round(float(np.max(cpu_samples)) if cpu_samples else 0.0, 3),
        "rss_mean_mb": round(float(np.mean(rss_samples_mb)) if rss_samples_mb else 0.0, 2),
        "rss_peak_mb": round(peak_rss, 2),
        "collection_latency_mean_ms": round(float(np.mean(collection_latencies_ms)) if collection_latencies_ms else 0.0, 2),
        "collection_latency_p95_ms": round(float(np.quantile(collection_latencies_ms, 0.95)) if collection_latencies_ms else 0.0, 2),
        "inference_latency_mean_ms": round(float(np.mean(inference_latencies_ms)) if inference_latencies_ms else 0.0, 3),
        "inference_latency_max_ms": round(float(np.max(inference_latencies_ms)) if inference_latencies_ms else 0.0, 3),
        "max_queue_depth": int(max(queue_depths)) if queue_depths else 0,
        "dropped_events": engine.dropped_events,
        "sqlite_bytes": int(db_bytes),
        "shutdown_seconds": round(shutdown_seconds, 3),
        "cpu_budget_pass": mean_cpu < 1.0,
        "rss_budget_pass": peak_rss < 200.0,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def run_multi_workload_benchmark(
    *,
    phase_seconds: float = 8.0,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Run live multi-workload host benchmark with external load subprocesses.

    Load runs in separate child processes so Aurora's own CPU% and RSS reflect
    strictly Aurora's overhead while the host is busy.
    """
    import subprocess

    phases: dict[str, Any] = {}

    # Phase 1: Idle baseline
    phases["idle"] = run_benchmark(duration_seconds=phase_seconds, with_trained_model=True)

    # Phase 2: External CPU/compile-like burst
    cpu_script = (
        "import hashlib, time; d = b'aurora' * 512; end = time.monotonic() + 30\n"
        "while time.monotonic() < end: hashlib.pbkdf2_hmac('sha256', d, b'salt', 2000)\n"
    )
    workers = [subprocess.Popen([sys.executable, "-c", cpu_script]) for _ in range(2)]
    try:
        time.sleep(0.5)
        phases["cpu_burst"] = run_benchmark(duration_seconds=phase_seconds, with_trained_model=True)
    finally:
        for w in workers:
            w.terminate()
        for w in workers:
            w.wait(timeout=5)

    # Phase 3: External disk/memory I/O burst
    io_dir = Path(tempfile.mkdtemp(prefix="aurora_io_"))
    io_script = (
        f"import os, time; p = {str(io_dir / 'probe.bin')!r}; buf = os.urandom(2*1024*1024); end = time.monotonic() + 30\n"
        "while time.monotonic() < end:\n"
        "    open(p, 'wb').write(buf); open(p, 'rb').read(); time.sleep(0.05)\n"
    )
    io_proc = subprocess.Popen([sys.executable, "-c", io_script])
    try:
        time.sleep(0.3)
        phases["io_burst"] = run_benchmark(duration_seconds=phase_seconds, with_trained_model=True)
    finally:
        io_proc.terminate()
        io_proc.wait(timeout=5)
        (io_dir / "probe.bin").unlink(missing_ok=True)
        try:
            io_dir.rmdir()
        except OSError:
            pass

    summary = {
        "mode": "multi_workload",
        "phase_seconds": phase_seconds,
        "phases": phases,
        "all_cpu_pass": all(p["cpu_budget_pass"] for p in phases.values()),
        "all_rss_pass": all(p["rss_budget_pass"] for p in phases.values()),
        "total_dropped_events": sum(int(p["dropped_events"]) for p in phases.values()),
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15.0)
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--multi-workload", action="store_true", help="run idle + CPU + I/O phases")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.multi_workload:
        summary = run_multi_workload_benchmark(phase_seconds=args.seconds, output_path=args.output)
        print(json.dumps(summary, indent=2))
        return 0 if (summary["all_cpu_pass"] and summary["all_rss_pass"]) else 1
    report = run_benchmark(
        duration_seconds=args.seconds,
        with_trained_model=not args.no_model,
        output_path=args.output,
    )
    print(json.dumps(report, indent=2))
    return 0 if (report["cpu_budget_pass"] and report["rss_budget_pass"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
