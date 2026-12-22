"""
Aurora-ML SQLite Storage Layer (WAL mode, daily rotation, schema versioning).

Connection ownership rules
--------------------------
* A ``MetricsDB`` object is shared between threads, but every SQLite
  connection belongs to exactly one thread (``threading.local``).
* A worker thread closes *its own* connection with ``close()`` (or by using
  ``with db.thread_connection():``) before it exits.
* The runtime that created the ``MetricsDB`` calls ``close_all()`` once, after
  every worker thread has been joined. ``close_all()`` closes any connection a
  thread forgot to close, checkpoints the WAL, and marks the object closed;
  further use raises ``StorageClosedError`` instead of silently reopening.
"""

from __future__ import annotations

import contextlib
import logging
import os
import re
import json
import sqlite3
import threading
import time
from datetime import datetime, date
from pathlib import Path
from typing import Optional, List, Iterator

from config import (
    DB_PATH,
    RETENTION_DAYS,
    SCHEMA_VERSION,
    MACHINE_ID,
)
from Core.schema_v2 import (
    SystemSnapshotV2,
    SCHEMA_V2_SQL,
    INSERT_SQL,
    INSERT_COLUMNS,
    daily_table_name,
)
from Core.alerts import Alert


LOGGER = logging.getLogger(__name__)
_TABLE_RE = re.compile(r"metrics_\d{8}")


class StorageClosedError(RuntimeError):
    """Raised when a closed MetricsDB is used again."""


def _validated_table(name: str) -> str:
    """Return ``name`` if it is a date-derived metrics table identifier.

    Every SQL statement that interpolates a table name must go through this
    helper; values are always bound as parameters.
    """
    if not isinstance(name, str) or not _TABLE_RE.fullmatch(name):
        raise ValueError(f"Invalid metrics table identifier: {name!r}")
    try:
        datetime.strptime(name.removeprefix("metrics_"), "%Y%m%d")
    except ValueError as exc:
        raise ValueError(f"Invalid metrics table date: {name!r}") from exc
    return name


def list_metric_tables(conn: sqlite3.Connection) -> list[str]:
    """Return validated daily metric table names present in ``conn``."""
    tables = []
    for (name,) in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'metrics_[0-9]*'"
    ):
        try:
            tables.append(_validated_table(name))
        except ValueError:
            continue
    return sorted(tables)


ALERT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    module TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
    title TEXT NOT NULL,
    signals_json TEXT NOT NULL,
    grouped_count INTEGER NOT NULL DEFAULT 1 CHECK (grouped_count >= 1),
    dismissed INTEGER NOT NULL DEFAULT 0,
    marked_normal INTEGER NOT NULL DEFAULT 0,
    dedupe_key TEXT,
    last_seen_epoch REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_alerts_timestamp ON alerts(timestamp);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity, dismissed);
CREATE INDEX IF NOT EXISTS idx_alerts_dedupe ON alerts(dedupe_key, last_seen_epoch);

CREATE TABLE IF NOT EXISTS file_observations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    observed_at TEXT NOT NULL,
    file_path TEXT NOT NULL,
    event_kind TEXT NOT NULL,
    sha256 TEXT,
    file_size INTEGER,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_file_observations_path_time
    ON file_observations(file_path, observed_at);
"""


class MetricsDB:
    """Thread-safe SQLite database with WAL mode and daily table rotation."""

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._local = threading.local()
        self._table_lock = threading.Lock()
        self._registry_lock = threading.Lock()
        # thread ident -> connection owned by that thread
        self._connections: dict[int, sqlite3.Connection] = {}
        self._closed = False
        self._current_day: Optional[str] = None
        self._ensure_db_dir()
        self._init_db()

    def _ensure_db_dir(self) -> None:
        Path(self.db_path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def open_connection_count(self) -> int:
        with self._registry_lock:
            return len(self._connections)

    def _get_conn(self) -> sqlite3.Connection:
        """Get (or lazily open) the calling thread's own connection."""
        if self._closed:
            raise StorageClosedError(f"MetricsDB({self.db_path}) has been closed")
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.row_factory = sqlite3.Row
            self._local.conn = conn
            with self._registry_lock:
                self._connections[threading.get_ident()] = conn
        return conn

    def connection(self) -> sqlite3.Connection:
        """Public accessor for the calling thread's connection (used by sibling stores)."""
        return self._get_conn()

    @contextlib.contextmanager
    def thread_connection(self) -> Iterator[sqlite3.Connection]:
        """Scope a worker thread's connection: commit and close it on exit."""
        conn = self._get_conn()
        try:
            yield conn
        finally:
            self.flush()
            self.close()

    def _init_db(self) -> None:
        """Initialize migration metadata; daily metric tables are created on demand."""
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(SCHEMA_V2_SQL)
        # Record initial migration if not exists
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
            (SCHEMA_VERSION, datetime.now().isoformat(), "Initial v2 schema"),
        )
        conn.executescript(ALERT_SCHEMA_SQL)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
            (3, datetime.now().isoformat(), "Module B alert and file observation schema"),
        )
        conn.commit()
        conn.close()
        if os.name != "nt" and os.path.exists(self.db_path):
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def _get_today_table(self) -> str:
        """Get today's daily table name, creating it if needed."""
        today = date.today().isoformat()
        table = _validated_table(daily_table_name(today))
        with self._table_lock:
            if self._current_day != today:
                conn = self._get_conn()
                # A new table is created at day rollover, keeping each table bounded.
                conn.execute(f"""
                    CREATE TABLE IF NOT EXISTS {table} (
                    timestamp TEXT NOT NULL,
                    timestamp_ns INTEGER NOT NULL,
                    machine_id TEXT NOT NULL,
                    schema_version INTEGER NOT NULL,
                    workload_tag TEXT NOT NULL,

                    cpu_pct REAL NOT NULL,
                    cpu_per_core_pct TEXT,
                    cpu_package_temp_c REAL,
                    cpu_core_clocks_mhz TEXT,

                    ram_pct REAL NOT NULL,
                    ram_used_mb REAL NOT NULL,
                    ram_available_mb REAL NOT NULL,
                    ram_total_mb REAL NOT NULL,

                    disk_pct REAL NOT NULL,
                    disk_free_gb REAL NOT NULL,
                    disk_total_gb REAL NOT NULL,

                    bandwidth_kbps REAL NOT NULL,
                    packet_rate_pps REAL NOT NULL,

                    gpu_util_pct REAL,
                    gpu_mem_used_mb REAL,
                    gpu_mem_total_mb REAL,
                    gpu_mem_pct REAL,
                    gpu_temp_c REAL,
                    gpu_power_w REAL,
                    gpu_power_limit_w REAL,
                    gpu_core_clock_mhz REAL,
                    gpu_mem_clock_mhz REAL,
                    gpu_fan_pct REAL,
                    gpu_throttle_reasons TEXT,

                    top_cpu_processes TEXT,
                    top_gpu_processes TEXT,

                    collector_cpu_pct REAL NOT NULL,
                    collector_rss_mb REAL NOT NULL,

                    cpu_delta REAL NOT NULL,
                    ram_delta REAL NOT NULL,
                    cpu_rolling_mean REAL NOT NULL,
                    ram_rolling_mean REAL NOT NULL,
                    cpu_rolling_std REAL NOT NULL,
                    ram_rolling_std REAL NOT NULL,
                    bw_rolling_mean REAL NOT NULL,
                    bw_spike REAL NOT NULL,

                    PRIMARY KEY (timestamp_ns, machine_id)
                    );
                """)
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_timestamp ON {table}(timestamp);")  # noqa: E501 - table validated
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_machine ON {table}(machine_id);")
                conn.execute(f"CREATE INDEX IF NOT EXISTS idx_{table}_workload ON {table}(workload_tag);")
                conn.commit()
                self._current_day = today
        return table

    def insert(self, snapshot: SystemSnapshotV2) -> None:
        """Insert a snapshot into today's daily table."""
        table = _validated_table(self._get_today_table())
        row = snapshot.to_sqlite_row()
        values = [row[col] for col in INSERT_COLUMNS]
        conn = self._get_conn()
        conn.execute(INSERT_SQL.format(table=table), values)
        conn.commit()

    def insert_batch(self, snapshots: List[SystemSnapshotV2]) -> None:
        """Insert multiple snapshots in a single transaction."""
        if not snapshots:
            return
        table = _validated_table(self._get_today_table())
        # Use table-specific INSERT
        sql = INSERT_SQL.format(table=table)
        conn = self._get_conn()
        conn.executemany(sql, [[s.to_sqlite_row()[col] for col in INSERT_COLUMNS] for s in snapshots])
        conn.commit()

    def query(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        machine_id: Optional[str] = None,
        workload_tag: Optional[str] = None,
        limit: int = 1000,
    ) -> List[SystemSnapshotV2]:
        """Query snapshots across daily tables."""
        conn = self._get_conn()
        conditions = []
        params = []

        if start:
            conditions.append("timestamp >= ?")
            params.append(start.strftime("%Y-%m-%d %H:%M:%S"))
        if end:
            conditions.append("timestamp <= ?")
            params.append(end.strftime("%Y-%m-%d %H:%M:%S"))
        if machine_id:
            conditions.append("machine_id = ?")
            params.append(machine_id)
        if workload_tag:
            conditions.append("workload_tag = ?")
            params.append(workload_tag)

        tables = list_metric_tables(conn)
        if not tables or limit <= 0:
            return []

        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        union = " UNION ALL ".join(
            f'SELECT * FROM "{_validated_table(table)}" {where}' for table in tables  # noqa: S608
        )
        sql = f"SELECT * FROM ({union}) ORDER BY timestamp_ns DESC LIMIT ?"  # noqa: S608
        rows = conn.execute(sql, params * len(tables) + [limit]).fetchall()
        return [SystemSnapshotV2.from_sqlite_row(dict(r)) for r in rows]

    def get_latest(self, machine_id: str = MACHINE_ID) -> Optional[SystemSnapshotV2]:
        """Get most recent snapshot for a machine."""
        results = self.query(machine_id=machine_id, limit=1)
        return results[0] if results else None

    def count_today(self, machine_id: str = MACHINE_ID) -> int:
        """Count rows in today's table for a machine."""
        table = _validated_table(self._get_today_table())
        conn = self._get_conn()
        row = conn.execute(
            f'SELECT COUNT(*) FROM "{table}" WHERE machine_id = ?',  # noqa: S608
            (machine_id,),
        ).fetchone()
        return row[0] if row else 0

    def record_alert(
        self,
        alert: Alert,
        *,
        dedupe_key: Optional[str] = None,
        cooldown_seconds: float = 0.0,
    ) -> Alert:
        """Persist an alert, grouping matching repeats during its cooldown."""
        conn = self._get_conn()
        now = time.time()
        conn.execute("BEGIN IMMEDIATE")
        try:
            if dedupe_key and cooldown_seconds > 0:
                previous = conn.execute(
                    """SELECT id, timestamp, module, severity, title, signals_json, grouped_count
                       FROM alerts
                       WHERE dedupe_key = ? AND dismissed = 0 AND last_seen_epoch >= ?
                       ORDER BY last_seen_epoch DESC LIMIT 1""",
                    (dedupe_key, now - cooldown_seconds),
                ).fetchone()
                if previous:
                    signals = json.loads(previous["signals_json"])
                    signals["latest_repeat"] = alert.signals
                    grouped_count = previous["grouped_count"] + alert.grouped_count
                    conn.execute(
                        """UPDATE alerts SET signals_json = ?, grouped_count = ?, last_seen_epoch = ?
                           WHERE id = ?""",
                        (json.dumps(signals, ensure_ascii=False), grouped_count, now, previous["id"]),
                    )
                    conn.commit()
                    return Alert(
                        id=previous["id"],
                        timestamp=previous["timestamp"],
                        module=previous["module"],
                        severity=previous["severity"],
                        title=previous["title"],
                        signals=signals,
                        grouped_count=grouped_count,
                    )

            conn.execute(
                """INSERT INTO alerts
                   (id, timestamp, module, severity, title, signals_json, grouped_count,
                    dismissed, marked_normal, dedupe_key, last_seen_epoch)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0, ?, ?)""",
                (
                    alert.id,
                    alert.timestamp,
                    alert.module,
                    alert.severity,
                    alert.title,
                    json.dumps(alert.signals, ensure_ascii=False),
                    alert.grouped_count,
                    dedupe_key,
                    now,
                ),
            )
            conn.commit()
            return alert
        except BaseException:
            # Roll back on any failure (including interrupts) and propagate.
            conn.rollback()
            raise

    def get_alerts(self, limit: int = 500, *, include_dismissed: bool = True) -> list[Alert]:
        """Read recent alerts in reverse chronological order."""
        if limit <= 0:
            return []
        if include_dismissed:
            rows = self._get_conn().execute(
                "SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = self._get_conn().execute(
                "SELECT * FROM alerts WHERE dismissed = 0 ORDER BY timestamp DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            Alert(
                id=row["id"], timestamp=row["timestamp"], module=row["module"],
                severity=row["severity"], title=row["title"],
                signals=json.loads(row["signals_json"]), grouped_count=row["grouped_count"],
                dismissed=bool(row["dismissed"]), marked_normal=bool(row["marked_normal"]),
            )
            for row in rows
        ]

    def dismiss_alert(self, alert_id: str) -> bool:
        """Mark an alert dismissed by its tray notification or log view."""
        cursor = self._get_conn().execute(
            "UPDATE alerts SET dismissed = 1 WHERE id = ?", (alert_id,)
        )
        self._get_conn().commit()
        return cursor.rowcount > 0

    def mark_alert_normal(self, alert_id: str) -> bool:
        """Store user feedback that an alert was expected/normal (suppresses identical future repeats)."""
        cursor = self._get_conn().execute(
            "UPDATE alerts SET marked_normal = 1, dismissed = 1 WHERE id = ?", (alert_id,)
        )
        self._get_conn().commit()
        return cursor.rowcount > 0

    def is_dedupe_key_normal(self, dedupe_key: str) -> bool:
        """Return True if the operator previously marked this exact dedupe_key as normal."""
        if not dedupe_key:
            return False
        row = self._get_conn().execute(
            "SELECT 1 FROM alerts WHERE dedupe_key = ? AND marked_normal = 1 LIMIT 1",
            (dedupe_key,),
        ).fetchone()
        return row is not None

    def record_file_observation(
        self,
        *,
        file_path: str,
        event_kind: str,
        sha256: Optional[str],
        file_size: Optional[int],
        error: Optional[str] = None,
        observed_at: Optional[str] = None,
    ) -> int:
        """Record each executable/critical file observation and its digest."""
        cursor = self._get_conn().execute(
            """INSERT INTO file_observations
               (observed_at, file_path, event_kind, sha256, file_size, error)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (observed_at or datetime.now().astimezone().isoformat(), file_path,
             event_kind, sha256, file_size, error),
        )
        self._get_conn().commit()
        return int(cursor.lastrowid or 0)

    def get_file_observations(self, limit: int = 500) -> list[dict]:
        """Return recent file hashes for audit and evaluation tools."""
        rows = self._get_conn().execute(
            "SELECT * FROM file_observations ORDER BY id DESC LIMIT ?", (max(limit, 0),)
        ).fetchall()
        return [dict(row) for row in rows]

    def prune_old_data(self, *, cmdline_retention_hours: float = 24.0) -> int:
        """Drop daily tables & alerts older than RETENTION_DAYS and scrub expired cmdline summaries."""
        cutoff = date.fromordinal(date.today().toordinal() - RETENTION_DAYS)
        cutoff_iso = datetime.combine(cutoff, datetime.min.time()).isoformat()
        conn = self._get_conn()
        dropped = 0
        for table in list_metric_tables(conn):
            table_date = datetime.strptime(table.removeprefix("metrics_"), "%Y%m%d").date()
            if table_date < cutoff:
                conn.execute(f'DROP TABLE "{_validated_table(table)}"')
                dropped += 1
        # Enforce retention on alerts & file observations too.
        conn.execute("DELETE FROM alerts WHERE timestamp < ? AND marked_normal = 0", (cutoff_iso,))
        conn.execute("DELETE FROM file_observations WHERE observed_at < ?", (cutoff_iso,))

        # Scrub potentially sensitive command-line summaries from aged incidents (> 24h)
        # while retaining forensic hashes, PIDs, rules, and explanations.
        has_inc = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='incidents'"
        ).fetchone()
        if has_inc is not None:
            cmd_cutoff = datetime.fromtimestamp(
                time.time() - max(0.0, cmdline_retention_hours) * 3600.0
            ).astimezone().isoformat()
            rows = conn.execute(
                "SELECT id, process_info_json FROM incidents WHERE updated_at < ?",
                (cmd_cutoff,),
            ).fetchall()
            for row in rows:
                try:
                    pinfo = json.loads(row["process_info_json"] or "{}")
                except ValueError:
                    continue
                if isinstance(pinfo, dict) and pinfo.get("cmdline_summary"):
                    pinfo["cmdline_summary"] = "[EXPIRED]"
                    conn.execute(
                        "UPDATE incidents SET process_info_json = ? WHERE id = ?",
                        (json.dumps(pinfo, ensure_ascii=False), row["id"]),
                    )
        conn.commit()
        return dropped

    def metric_tables(self) -> list[str]:
        """Validated names of the daily telemetry tables."""
        return list_metric_tables(self._get_conn())

    def count_snapshots(self) -> int:
        """Total telemetry rows across all retained daily tables."""
        conn = self._get_conn()
        return sum(
            conn.execute(f'SELECT COUNT(*) FROM "{_validated_table(t)}"').fetchone()[0]  # noqa: S608
            for t in list_metric_tables(conn)
        )

    def count_alerts(self) -> int:
        """Total stored alerts."""
        row = self._get_conn().execute("SELECT COUNT(*) FROM alerts").fetchone()
        return int(row[0]) if row else 0

    def count_file_observations(self) -> int:
        """Total stored file observations."""
        row = self._get_conn().execute("SELECT COUNT(*) FROM file_observations").fetchone()
        return int(row[0]) if row else 0


    def close(self) -> None:
        """Close the calling thread's connection (never another thread's)."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            return
        self._local.conn = None
        with self._registry_lock:
            for ident, registered in list(self._connections.items()):
                if registered is conn:
                    del self._connections[ident]
        try:
            conn.close()
        except sqlite3.Error as exc:
            LOGGER.warning("Error closing SQLite connection: %s", exc)

    def close_all(self) -> None:
        """Owner-only final shutdown, called after all worker threads are joined.

        Closes leftover connections, checkpoints the WAL, and marks the database
        closed so later use fails loudly instead of silently reopening.
        """
        if self._closed:
            return
        self.close()
        with self._registry_lock:
            leftovers = list(self._connections.items())
            self._connections.clear()
        for ident, conn in leftovers:
            LOGGER.debug("Closing SQLite connection left open by thread %s", ident)
            try:
                conn.close()
            except sqlite3.Error as exc:
                LOGGER.warning("Error closing leftover SQLite connection: %s", exc)
        try:
            with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        except sqlite3.Error as exc:
            LOGGER.warning("WAL checkpoint at shutdown failed: %s", exc)
        self._closed = True

    def flush(self) -> None:
        """Commit pending work on this thread's connection."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.commit()

    def __enter__(self) -> "MetricsDB":
        return self

    def __exit__(self, *args) -> None:
        self.close()


# Global instance
_db: Optional[MetricsDB] = None
_db_lock = threading.Lock()


def get_db() -> MetricsDB:
    """Get global database instance (thread-safe singleton)."""
    global _db
    with _db_lock:
        if _db is None or _db.closed:
            _db = MetricsDB()
        return _db


def close_db() -> None:
    """Close the global database and release all tracked connections."""
    global _db
    with _db_lock:
        db = _db
        _db = None
    if db is not None:
        db.close_all()
