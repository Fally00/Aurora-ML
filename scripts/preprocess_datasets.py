"""Normalize SWEAT, CICIDS 2017, and Aurora telemetry into reusable training tables."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
import zipfile
from pathlib import Path
from typing import Iterable

import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from Core.schema_v2 import daily_table_name
from config import DB_PATH


RESOURCE_COLUMNS = [
    "timestamp",
    "source",
    "source_label",
    "task",
    "label",
    "label_family",
    "source_file",
    "run_id",
    "sequence_index",
    "split",
    "infra",
    "benchmark",
    "cpu_pct",
    "cpu_mean",
    "cpu_max",
    "cpu_min",
    "cpu_std",
    "cpu_median",
    "cpu_frequency_ghz",
    "ram_pct",
    "ram_used_gb",
    "memory_util_gb",
    "disk_pct",
    "disk_read_ops",
    "disk_write_ops",
    "read_rate",
    "write_rate",
    "network_kbps",
    "packet_rate_pps",
    "gpu_util_pct",
    "gpu_mem_pct",
    "gpu_temp_c",
]

NETWORK_COLUMNS = [
    "timestamp",
    "source",
    "source_label",
    "task",
    "label",
    "label_family",
    "source_file",
    "run_id",
    "sequence_index",
    "split",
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
]

MASTER_COLUMNS = list(dict.fromkeys(RESOURCE_COLUMNS + NETWORK_COLUMNS))


def append_csv_to_master(output: Path, sources: Iterable[Path]) -> int:
    total = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MASTER_COLUMNS)
        writer.writeheader()
        for source in sources:
            if not source.exists():
                continue
            for chunk in pd.read_csv(source, chunksize=100_000, low_memory=False):
                chunk = chunk.replace([float("inf"), float("-inf")], pd.NA)
                for record in chunk.to_dict(orient="records"):
                    writer.writerow({column: record.get(column) for column in MASTER_COLUMNS})
                    total += 1
    return total


def _clean_label(value: object) -> str:
    text = re.sub(r"\s+", " ", str(value).strip())
    return text


def _assign_group_splits(groups: Iterable[str]) -> dict[str, str]:
    ordered = sorted(
        set(groups),
        key=lambda group: hashlib.sha256(group.encode("utf-8")).hexdigest(),
    )
    if len(ordered) < 3:
        return {group: "train" for group in ordered}

    holdout_count = max(1, round(len(ordered) * 0.1))
    train_count = len(ordered) - 2 * holdout_count
    assignments = {}
    for index, group in enumerate(ordered):
        if index < train_count:
            split = "train"
        elif index < train_count + holdout_count:
            split = "validation"
        else:
            split = "test"
        assignments[group] = split
    return assignments


def _split_counts(assignments: dict[str, str]) -> dict[str, int]:
    return {
        split: sum(value == split for value in assignments.values())
        for split in ("train", "validation", "test")
    }


def classify_network_label(label: object) -> tuple[str, str]:
    text = _clean_label(label).upper()
    if text == "BENIGN":
        return "benign", "benign"
    if "DDOS" in text:
        return "attack", "ddos"
    if "HULK" in text.upper():
        return "attack", "dos"
    if "GOLDENEYE" in text.upper():
        return "attack", "dos"
    if "SLOWLORIS" in text.upper():
        return "attack", "dos"
    if "SLOWHTTP" in text.upper():
        return "attack", "dos"
    if "HEARTBLEED" in text.upper():
        return "attack", "dos"
    if "PATATOR" in text.upper():
        return "attack", "brute_force"
    if "PORTSCAN" in text.upper() or "PORT SCAN" in text.upper():
        return "attack", "port_scan"
    if "BOT" in text.upper():
        return "attack", "bot"
    if "INFILTRATION" in text.upper():
        return "attack", "infiltration"
    if "WEB" in text.upper() or "XSS" in text.upper() or "SQL" in text.upper():
        return "attack", "web_attack"
    return "attack", "other"


def _csv_rows(path: str | Path, output: Path, columns: list[str], limit: int | None = None) -> int:
    rows = 0
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        for frame in pd.read_csv(path, chunksize=100_000, low_memory=False):
            frame = frame.replace([float("inf"), float("-inf")], pd.NA)
            for record in frame.to_dict(orient="records"):
                writer.writerow({column: record.get(column) for column in columns})
                rows += 1
                if limit is not None and rows >= limit:
                    return rows
    return rows


def process_sweat(zip_path: Path, output: Path, limit: int | None = None) -> tuple[int, dict]:
    rows_written = 0
    files_seen = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESOURCE_COLUMNS)
        writer.writeheader()

    with zipfile.ZipFile(zip_path) as archive:
        names = [
            name for name in archive.namelist()
            if name.startswith("preprocessed_data/") and name.lower().endswith(".csv")
        ]
        parsed_names = []
        for name in names:
            match = re.match(r"preprocessed_data/(Infra-[A-Z])/(cpu|memory|disk)-([^/]+)/[^/]+\.csv$", name)
            if not match:
                continue
            infra, workload, benchmark = match.groups()
            stem = Path(name).stem
            run_match = re.search(r"_(?:run|data)_(\d+)$", stem, re.IGNORECASE)
            run_token = run_match.group(1) if run_match else stem
            benchmark_id = f"{workload}-{benchmark}"
            run_id = f"{infra}/{benchmark_id}/run-{run_token}"
            parsed_names.append((name, infra, workload, benchmark_id, run_id))
        splits = _assign_group_splits(run_id for _, _, _, _, run_id in parsed_names)

        split_rows = {split: 0 for split in ("train", "validation", "test")}
        for name, infra, workload, benchmark_id, run_id in parsed_names:
            try:
                frame = pd.read_csv(archive.open(name), low_memory=False)
            except (pd.errors.EmptyDataError, UnicodeDecodeError, OSError):
                continue
            files_seen += 1
            frame = frame.replace([float("inf"), float("-inf")], pd.NA)
            with output.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=RESOURCE_COLUMNS)
                for sequence_index, (_, row) in enumerate(frame.iterrows()):
                    record = {
                        "source": "sweat",
                        "source_label": benchmark_id,
                        "task": "workload_classification",
                        "label": f"workload_{workload}",
                        "label_family": workload,
                        "source_file": name,
                        "run_id": run_id,
                        "sequence_index": sequence_index,
                        "split": splits[run_id],
                        "infra": infra,
                        "benchmark": benchmark_id,
                        "cpu_pct": row.get("cpu_mean"),
                        "cpu_mean": row.get("cpu_mean"),
                        "cpu_max": row.get("cpu_max"),
                        "cpu_min": row.get("cpu_min"),
                        "cpu_std": row.get("cpu_std"),
                        "cpu_median": row.get("cpu_median"),
                        "cpu_frequency_ghz": row.get("cpu_frequency_ghz"),
                        "memory_util_gb": row.get("memory_util_gb"),
                        "disk_read_ops": row.get("sda_read_count_during_interval"),
                        "disk_write_ops": row.get("sda_write_count_during_interval"),
                        "gpu_util_pct": pd.NA,
                        "gpu_mem_pct": pd.NA,
                        "gpu_temp_c": pd.NA,
                    }
                    writer.writerow(record)
                    rows_written += 1
                    split_rows[splits[run_id]] += 1
                    if limit is not None and rows_written >= limit:
                        return rows_written, {
                            "files_seen": files_seen,
                            "available_files": len(parsed_names),
                            "split_groups": _split_counts(splits),
                            "split_rows": split_rows,
                        }
    return rows_written, {
        "files_seen": files_seen,
        "available_files": len(parsed_names),
        "split_groups": _split_counts(splits),
        "split_rows": split_rows,
    }


def process_cicids(zip_path: Path, output: Path, limit: int | None = None) -> tuple[int, dict]:
    columns = {
        "Timestamp": "timestamp",
        "Flow Duration": "flow_duration",
        " Total Fwd Packets": "total_fwd_packets",
        " Total Backward Packets": "total_bwd_packets",
        " Total Length of Fwd Packets": "total_fwd_bytes",
        " Total Length of Bwd Packets": "total_bwd_bytes",
        "Flow Bytes/s": "flow_bytes_per_s",
        " Flow Packets/s": "flow_packets_per_s",
        " Flow IAT Mean": "flow_iat_mean",
        " Flow IAT Std": "flow_iat_std",
        " Flow IAT Max": "flow_iat_max",
        " Flow IAT Min": "flow_iat_min",
        " Packet Length Mean": "packet_length_mean",
        " Packet Length Std": "packet_length_std",
        " Packet Length Variance": "packet_length_variance",
        "Active Mean": "active_mean",
        "Active Std": "active_std",
        "Idle Mean": "idle_mean",
        "Idle Std": "idle_std",
        " Protocol": "protocol",
    }
    rows_written = 0
    files_seen = 0
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=NETWORK_COLUMNS)
        writer.writeheader()

    with zipfile.ZipFile(zip_path) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        splits = _assign_group_splits(names)
        split_rows = {split: 0 for split in ("train", "validation", "test")}
        for name in names:
            try:
                frame = pd.read_csv(archive.open(name), encoding="latin1", low_memory=False)
            except (pd.errors.EmptyDataError, UnicodeDecodeError, OSError):
                continue
            frame.columns = [str(column).strip() for column in frame.columns]
            label_column = next((column for column in frame.columns if column.lower() == "label"), None)
            if label_column is None:
                continue
            files_seen += 1
            frame = frame.replace([float("inf"), float("-inf")], pd.NA)
            with output.open("a", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=NETWORK_COLUMNS)
                run_id = Path(name).stem
                for sequence_index, (_, row) in enumerate(frame.iterrows()):
                    source_label = _clean_label(row[label_column])
                    label, family = classify_network_label(source_label)
                    record = {
                        "timestamp": row.get("Timestamp"),
                        "source": "cicids2017",
                        "source_label": source_label,
                        "task": "network_intrusion",
                        "label": label,
                        "label_family": family,
                        "source_file": name,
                        "run_id": run_id,
                        "sequence_index": sequence_index,
                        "split": splits[name],
                    }
                    for source_name, target_name in columns.items():
                        if target_name in {"timestamp", "protocol"}:
                            continue
                        record[target_name] = row.get(source_name.strip())
                    record["protocol"] = row.get("Protocol")
                    writer.writerow(record)
                    rows_written += 1
                    split_rows[splits[name]] += 1
                    if limit is not None and rows_written >= limit:
                        return rows_written, {
                            "files_seen": files_seen,
                            "available_files": len(names),
                            "split_groups": _split_counts(splits),
                            "split_rows": split_rows,
                        }
    return rows_written, {
        "files_seen": files_seen,
        "available_files": len(names),
        "split_groups": _split_counts(splits),
        "split_rows": split_rows,
    }


def process_aurora(db_path: Path, output: Path, limit: int | None = None) -> tuple[int, dict]:
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESOURCE_COLUMNS)
        writer.writeheader()

    if not db_path.exists():
        return 0, {"database_exists": False}

    connection = sqlite3.connect(db_path)
    try:
        tables = [
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
            if re.fullmatch(r"metrics_\d{8}", row[0])
        ]
    finally:
        if not tables:
            connection.close()
            return 0, {"database_exists": True, "metric_tables": 0}

    rows_written = 0
    columns = [
        "timestamp", "workload_tag", "cpu_pct", "cpu_delta", "cpu_rolling_mean",
        "cpu_rolling_std", "cpu_per_core_pct", "ram_pct", "ram_used_mb",
        "ram_available_mb", "disk_pct", "disk_free_gb", "disk_total_gb",
        "bandwidth_kbps", "packet_rate_pps", "gpu_util_pct", "gpu_mem_pct",
        "gpu_temp_c", "cpu_package_temp_c", "sda_placeholder",
    ]
    with output.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESOURCE_COLUMNS)
        for table in sorted(tables):
            cursor = connection.execute(
                f'SELECT timestamp,workload_tag,cpu_pct,cpu_delta,cpu_rolling_mean,'
                f'cpu_rolling_std,cpu_per_core_pct,ram_pct,ram_used_mb,ram_available_mb,'
                f'disk_pct,disk_free_gb,disk_total_gb,bandwidth_kbps,packet_rate_pps,'
                f'gpu_util_pct,gpu_mem_pct,gpu_temp_c,cpu_package_temp_c '
                f'FROM "{table}" ORDER BY timestamp_ns ASC'
            )
            for sequence_index, row in enumerate(cursor):
                workload = _clean_label(row[1]).lower()
                if not workload:
                    workload = "idle"
                record = {
                    "timestamp": row[0],
                    "source": "aurora_local",
                    "source_label": workload,
                    "task": "workload_classification",
                    "source_file": table,
                    "run_id": table,
                    "sequence_index": sequence_index,
                    "label": f"workload_{workload}" if workload in {"idle", "gaming", "compile", "browsing", "stress"} else "workload_unknown",
                    "label_family": workload,
                    "cpu_pct": row[2],
                    "ram_pct": row[7],
                    "ram_used_gb": None if row[8] is None else row[8] / 1024.0,
                    "disk_pct": row[10],
                    "network_kbps": row[13],
                    "packet_rate_pps": row[14],
                    "gpu_util_pct": row[15],
                    "gpu_mem_pct": row[16],
                    "gpu_temp_c": row[17],
                }
                writer.writerow(record)
                rows_written += 1
                if limit is not None and rows_written >= limit:
                    connection.close()
                    return rows_written, {"database_exists": True, "metric_tables": len(tables)}
    connection.close()
    return rows_written, {"database_exists": True, "metric_tables": len(tables)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweat", type=Path, default=Path.home() / "Downloads" / "SWEAT.zip")
    parser.add_argument("--cicids", type=Path, default=Path.home() / "Downloads" / "GeneratedLabelledFlows.zip")
    parser.add_argument("--aurora-db", type=Path, default=Path(DB_PATH))
    parser.add_argument("--output-dir", type=Path, default=_ROOT / "Data" / "datasets")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit per source")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    sweat_output = args.output_dir / "aurora_resource_sweat.csv"
    cic_output = args.output_dir / "aurora_network_cicids.csv"
    local_output = args.output_dir / "aurora_resource_local.csv"

    manifest = {"sources": {}, "outputs": {}}
    if args.sweat.exists():
        count, details = process_sweat(args.sweat, sweat_output, args.limit)
        manifest["sources"]["sweat"] = {"input": str(args.sweat), "rows": count, **details}
    else:
        manifest["sources"]["sweat"] = {"input": str(args.sweat), "rows": 0, "missing": True}

    if args.cicids.exists():
        count, details = process_cicids(args.cicids, cic_output, args.limit)
        manifest["sources"]["cicids2017"] = {"input": str(args.cicids), "rows": count, **details}
    else:
        manifest["sources"]["cicids2017"] = {"input": str(args.cicids), "rows": 0, "missing": True}

    count, details = process_aurora(args.aurora_db, local_output, args.limit)
    manifest["sources"]["aurora_local"] = {"input": str(args.aurora_db), "rows": count, **details}

    master_output = args.output_dir / "aurora_training_dataset.csv"
    master_rows = append_csv_to_master(
        master_output,
        (sweat_output, cic_output, local_output),
    )

    manifest["outputs"] = {
        "resource_sweat": str(sweat_output),
        "network_cicids": str(cic_output),
        "resource_local": str(local_output),
        "master": str(master_output),
        "master_rows": master_rows,
        "training_inputs": {
            "workload_classification": str(sweat_output),
            "network_intrusion": str(cic_output),
        },
    }
    manifest["split_policy"] = {
        "sweat": "Deterministic approximately 80/10/10 group split by infrastructure, benchmark, and run_id.",
        "cicids2017": "Deterministic approximately 80/10/10 group split by source_file.",
        "small_group_sets": "Fewer than three groups are assigned to train only.",
    }
    manifest_path = args.output_dir / "preprocessing_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
