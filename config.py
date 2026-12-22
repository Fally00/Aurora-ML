"""Configuration for Aurora runtime paths and collector settings."""


from __future__ import annotations

import os
import socket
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

# Machine identifier: set AURORA_MACHINE_ID to a custom label, or set it to
# "auto" to derive from the host name. Defaults to "laptop" for backward
# compatibility with existing telemetry and tests.
_raw_machine_id = os.environ.get("AURORA_MACHINE_ID", "laptop").strip()
if _raw_machine_id.lower() == "auto":
    MACHINE_ID = socket.gethostname() or "laptop"
else:
    MACHINE_ID = _raw_machine_id or "laptop"

# Schema version for v2 snapshots
SCHEMA_VERSION = 2

# SQLite database path (WAL mode)
DB_DIR = os.path.join(DATA_DIR, "db")
DB_PATH = os.path.join(DB_DIR, "aurora_metrics.db")

# Data retention (days)
RETENTION_DAYS = 7

# Workload tag file (re-read each cycle)
WORKLOAD_TAG_FILE = os.path.join(DATA_DIR, "workload_tag.txt")

# Valid workload tags (user-assignable labels)
VALID_WORKLOAD_TAGS = {"idle", "gaming", "compile", "browsing", "stress"}

# Autonomous defender runtime paths
MODELS_DIR = os.path.join(DATA_DIR, "models")
PROFILES_PATH = os.path.join(DATA_DIR, "workload_profiles.json")
QUARANTINE_DIR = os.path.join(DATA_DIR, "quarantine")
AUDIT_LOG_PATH = os.path.join(DATA_DIR, "db", "response_audit.jsonl")
AUTONOMY_CONFIG_PATH = os.path.join(DATA_DIR, "autonomy_mode.json")
EMERGENCY_DISABLE_FILE = os.path.join(DATA_DIR, "autonomy_disabled")

# On-demand GPU assistant runtime paths and host RAM budget
LLM_DIR = os.path.join(DATA_DIR, "llm")
ASSISTANT_POLICY_PATH = os.path.join(DATA_DIR, "assistant_policy.json")
AURORA_RSS_BUDGET_MB = 200.0

# Local engine IPC state & isolated WebView2/Edge app profile
IPC_STATE_PATH = os.path.join(DATA_DIR, "ipc_state.json")
GUI_PROFILE_DIR = os.path.join(DATA_DIR, "webui_profile")

