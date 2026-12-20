# Aurora-ML Architecture

## System Data Flow

```mermaid
flowchart LR
    subgraph Telemetry["Telemetry & Sensors (1 Hz + Event-Driven)"]
        C[Collector v2\npsutil + NVML + LHM]
        PT[ProcessTracker\nlifecycle + ancestry + SHA-256]
        NT[NetworkTracker\nsockets + external endpoints]
        FM[Module B FileMonitor\nwatchdog OS notifications]
        EL[WindowsEventLogListener\n1102/104 + 7045/4697/4698/4720/4732/5001]
    end

    subgraph Storage["WAL SQLite Storage (MetricsDB)"]
        DB[(aurora_metrics.db\nmetrics_YYYYMMDD, alerts,\nfile_observations, incidents,\nresponse_actions)]
    end

    subgraph Engine["DefenseEngine (Bounded Queue Worker)"]
        WL[WorkloadEngine\n6 classes + hysteresis + abstention]
        PR[WorkloadProfileStore\nEWMA + MAD + anti-poisoning]
        ML[MLDetectionEngine\nNumPy IsolationForest + Softmax\nSHA-256 Registry]
        PA[ProcessBehaviorAnalyzer]
        NA[NetworkBehaviorAnalyzer]
        TD[TemporalAnomalyDetector\nsustained + CUSUM + sequences]
        IM[IncidentManager\nEntity correlation + Noisy-OR\nEvidence snapshot + Explain]
    end

    subgraph Response["ResponseEngine (Strict Safety)"]
        POL[SafetyPolicy\nOBSERVE / ASSIST / AUTO\nImmutable OS Allowlists]
        ACT[Reversible Actions\nSuspend / Quarantine / Temp IP Block]
        AUD[(SHA-256 Hash-Chained\nresponse_audit.jsonl)]
    end

    subgraph UI["Operator Interfaces"]
        TUI[Textual Operational Dashboard\naurora_ui.py]
        CLI[CLI\npython -m aurora]
    end

    C -->|insert_batch| DB
    C -->|on_snapshot| Engine
    FM -->|record_alert / obs| DB
    EL --> FM
    FM -->|on_alert| Engine
    PT --> Engine
    NT --> Engine

    WL --> PR
    WL --> ML
    PR --> ML
    ML --> TD
    PA --> TD
    NA --> TD
    TD --> IM
    IM --> DB
    IM --> POL
    POL --> ACT
    POL --> AUD
    ACT --> AUD
    ACT --> DB

    DB --> TUI
    Engine -->|lock-free state_snapshot| TUI
    DB --> CLI
    AUD --> CLI
```

## Thread & Storage Ownership Rules

1. **Thread-local connections:** `MetricsDB` is shared across threads, but every SQLite connection lives in `threading.local()` and is tracked in an internal registry (`_connections`).
2. **Thread-owned teardown:** Every worker thread (`aurora-collector`, `aurora-monitor-bootstrap`, `aurora-file-monitor`, `aurora-defense-engine`) flushes and closes **only its own** connection via `storage.flush(); storage.close()` (or `with db.thread_connection():`) in its `finally:` block.
3. **Owner-only final close:** After all worker threads are joined, the lifecycle owner calls `close_all()` (or `close_db()`), which closes any leaked connections, runs `PRAGMA wal_checkpoint(TRUNCATE);`, and transitions `MetricsDB` to `closed=True`. Subsequent access raises `StorageClosedError` rather than silently reopening.
4. **Validated dynamic SQL:** Every date-derived daily table name (`metrics_YYYYMMDD`) passes through `Data.storage._validated_table()` before query construction; all query values use SQLite `?` parameter bindings.

## Model Lifecycle & Artifact Safety

- **Zero pickle policy:** `.pkl`, `.pickle`, `.joblib`, and `.dill` files are never loaded and are rejected by `ModelRegistry.verify_version()`.
- **Format:** Each model version in `<DATA_DIR>/models/<name>/<version>/` stores:
  - `model.json`: hyperparameters, feature names, `schema_version`, and `schema_hash`.
  - `weights.npz`: compressed NumPy arrays loaded strictly with `allow_pickle=False`.
  - `manifest.json`: SHA-256 digests of every artifact file, dataset fingerprint, split policy, seed, and held-out test metrics.
- **Leakage prevention:** Training uses `chronological_purged_split()` (70% train / 15% validation / 15% test with a temporal purge gap) and excludes timestamps coinciding with unapproved warning/critical alerts.
- **Atomic activation & rollback:** `active.json` is updated via write-to-temp + `os.replace()` and retains a history stack for `aurora models rollback <name>`.

## Response Safety Invariants

- **Default mode:** `OBSERVE` (read-only).
- **ML alone never acts:** Statistical/ML-only incidents are capped at confidence `<= 0.65` and fail `incident.has_non_ml_corroboration()`.
- **AUTO requires:** `not emergency_disabled`, `>= 2` independent sources, at least one concrete host source, confidence `>= 0.85`, and passing every immutable OS process/path/IP allowlist check.
- **Auditability:** Every decision (`mode_change`, `abstain`, `pending`, `execute`, `undo`, `deny`, `emergency_disable`, `error`) is appended to `response_audit.jsonl` with a verifiable SHA-256 hash chain (`aurora audit --verify`).
