"""Export collected Aurora telemetry as a CSV training/preprocessing source."""

from __future__ import annotations

import argparse
import csv
import sqlite3
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from Data.storage import MetricsDB  # noqa: E402
from config import DB_PATH  # noqa: E402


EXPORT_COLUMNS = [
    "timestamp",
    "timestamp_ns",
    "machine_id",
    "workload_tag",
    "cpu_pct",
    "cpu_delta",
    "cpu_rolling_mean",
    "cpu_rolling_std",
    "ram_pct",
    "ram_delta",
    "ram_rolling_mean",
    "ram_rolling_std",
    "disk_pct",
    "bandwidth_kbps",
    "packet_rate_pps",
    "bw_rolling_mean",
    "bw_spike",
    "gpu_util_pct",
    "gpu_mem_pct",
    "gpu_temp_c",
    "gpu_power_w",
    "gpu_core_clock_mhz",
    "gpu_mem_clock_mhz",
    "gpu_fan_pct",
]


def export_training_csv(output: Path, *, db_path: str = DB_PATH, limit: int = 100000) -> int:
    """Write newest stored snapshots to CSV and return the exported row count."""
    if limit <= 0:
        raise ValueError("limit must be positive")

    storage = MetricsDB(db_path)
    try:
        snapshots = storage.query(limit=limit)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=EXPORT_COLUMNS)
            writer.writeheader()
            for snapshot in snapshots:
                writer.writerow({
                    column: getattr(snapshot, column)
                    for column in EXPORT_COLUMNS
                })
        return len(snapshots)
    finally:
        storage.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="CSV file to create")
    parser.add_argument("--database", type=Path, default=None, help="Optional SQLite database path")
    parser.add_argument("--limit", type=int, default=100000, help="Maximum newest snapshots to export")
    args = parser.parse_args(argv)

    try:
        db_path = str(args.database) if args.database is not None else DB_PATH
        count = export_training_csv(args.output, db_path=db_path, limit=args.limit)
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(f"Could not export training data: {exc}", file=sys.stderr)
        return 2
    print(f"Exported {count} snapshots to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
