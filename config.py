"""Configuration for Aurora runtime paths and collector settings."""


from __future__ import annotations

import os
import sys


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# Runtime data location
if getattr(sys, "frozen", False):
    # PyInstaller one-file extracts code to a temporary directory. Runtime data
    # must live in a stable, user-writable location instead of that directory.
    DATA_DIR = os.path.join(
        os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "Aurora", "Data"
    )
else:
    DATA_DIR = os.path.join(ROOT_DIR, "Data")
# --- Phase 2 Collector v2 ---
# Polling interval in seconds (v2 uses 1s)
POLL_INTERVAL_V2 = 1
ROLLING_WINDOW_V2 = 60
DB_FLUSH_INTERVAL = 1.0
DB_BATCH_SIZE = 10

# Machine identifier: "laptop" | "desktop" | auto-detect via hostname
MACHINE_ID = os.environ.get("AURORA_MACHINE_ID", "laptop")

# Schema version for v2 snapshots
SCHEMA_VERSION = 2

# SQLite database path (WAL mode)
DB_DIR = os.path.join(DATA_DIR, "db")
DB_PATH = os.path.join(DB_DIR, "aurora_metrics.db")

# Data retention (days)
RETENTION_DAYS = 7

# Workload tag file (re-read each cycle)
WORKLOAD_TAG_FILE = os.path.join(DATA_DIR, "workload_tag.txt")

# Valid workload tags
VALID_WORKLOAD_TAGS = {"idle", "gaming", "compile", "browsing", "stress"}
