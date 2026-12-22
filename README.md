# Aurora-ML

Aurora is a **local-first, workload-aware, ML-driven Windows endpoint defense platform** with an on-demand, GPU-only conversational assistant. It combines 1 Hz hardware and process telemetry, OS filesystem and Windows Event Log monitoring, workload-contextual behavioral profiling, pure-NumPy local machine learning, multi-source incident correlation, and strictly guarded, reversible response modes (`OBSERVE`, `ASSIST`, `AUTO`).

> **Architecture & Aurora-4B guides:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/AURORA_4B_TRAINING.md](docs/AURORA_4B_TRAINING.md)
> **Default posture is safe:** Aurora starts in **`OBSERVE`** mode and never modifies the host unless an operator explicitly enables `ASSIST` (explicit approval per action) or `AUTO` (strict multi-source high-confidence reversible containment).

---

## Validation Status Matrix

Aurora distinguishes clearly between what is implemented, mocked, host-validated, and still pending:

| Capability | Implemented | Unit / Integration / Safety Tests | Validated on Windows Host | Validated Under Multi-Workload Soak / Hardware |
|---|---|---|---|---|
| Storage WAL, thread ownership, SQL validation | Yes | Yes (core stabilization & concurrency suite) | Yes | Partial (short live runs; 7-day rollover tested via mocks) |
| Collector v2 + NVML GPU telemetry | Yes | Yes | Yes (live RTX NVML verified: util, temp, VRAM) | Pending 10-min multi-workload hardware soak |
| LibreHardwareMonitor CPU package temp | Yes | Yes (mocked WMI) | Degrades cleanly when LHM is not running | Pending host run with LHM WMI active |
| Process & network lifecycle trackers | Yes | Yes (incl. argument-aware cmdline credential redaction & 24h incident expiry) | Process tracker live; network table requires host (non-sandbox) | Pending elevated multi-workload soak |
| Module B watchdog file monitor | Yes | Yes (ephemeral scratch suppression, delete-burst escalation, persistent mark-normal) | Yes (real Windows scenario runner) | Pending sustained high-churn workload soak |
| Windows Event Log subscriptions (1102, 104, 7045, 4697, 4698, 4720, 4732, 5001) | Yes | Yes (mocked Win32 APIs) | Degrades cleanly without elevation | Pending elevated Windows Event Log soak |
| Workload classification + per-workload baselines + drift freeze & durable rollback | Yes | Yes (probationary guard, persistent trusted snapshots, drift freeze across restarts) | Yes (live benchmark ticks) | Pending 5-workload labeled hardware recordings |
| Local pure-NumPy Isolation Forest + Softmax + SHA-256 Registry + Rollback | Yes | Yes (tamper/pickle rejection, purged splits) | Yes (0.26 ms mean inference; local + SWEAT/CICIDS models trained & verified) | Pending evaluation on multi-day 5-workload host recordings |
| Multi-source incident correlation & priority-fair event ingestion | Yes | Yes (Priority 1 alert SQLite spillover + 1:1 fair scheduling + snapshot anti-starvation) | Yes (SQLite persistence + UI/IPC inspection) | Pending adversarial red-team test VM validation |
| Autonomous response (`OBSERVE` / `ASSIST` / `AUTO`), allowlists, undo, SHA-256 audit log | Yes | Yes (HMAC vault restore, symlink/reparse rejection, fail-closed PID identity, serialized panic/reset/undo, Win32 ACLs) | Quarantine vault live; `netsh` & process suspend tested via mocks/injectors | Pending elevated live firewall & isolated VM adversarial testing |
| On-demand GPU Assistant (`a` screen, Desktop GUI tab, `aurora chat`, `aurora llm`) | Yes | Yes (prompt-injection, gaming/VRAM governor, Win32 Job Object, SHA-256 tamper, Aurora-4B dataset verifier & eval harness) | Yes (grounded mode + live RTX 5050 VRAM probe verified) | Pending live `llama-server.exe` + `Aurora-4B-Defender-Q4_K_M.gguf` token-speed soak |
| Desktop GUI / Win32 Tray / Loopback IPC, Textual TUI, CLI, & `--onedir` bundle | Yes | Yes (`204 passed`, `> 75%` coverage, CI min `65%`, adversarial safety suite) | Yes (`dist\Aurora\Aurora.exe` + `aurora-cli.exe` built & smoke-tested in CI) | Pending CI release signing/distribution |

---

## Architecture Overview

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for component ownership rules, thread/storage lifecycle guarantees, and data-flow diagrams.

```text
aurora/
  __main__.py          python -m aurora entry point
  health.py            Thread-safe component health & staleness registry
  engine.py            Priority-aware DefenseEngine (alert SQLite spillover, fair scheduling, synchronized lifecycle)
  ipc.py               Authenticated 127.0.0.1 loopback HTTP + SSE server, 60-sample ring buffer, thin RPC client
  incidents.py         Entity-graph correlator, noisy-OR scoring, SQLite incident store, explanations
  telemetry/
    process_tracker.py Process lifecycle, PPID ancestry, LRU SHA-256 exe hash cache, argument-aware cmdline redaction
    network_tracker.py Active inet sockets, durations, external endpoint ownership
  workload/
    classifier.py      6-class workload classifier (idle/browsing/compile/gaming/stress/unknown) + hysteresis
    profiles.py        Per-workload EWMA + MAD baselines, probationary drift guard, persistent snapshots & drift freeze
  ml/
    features.py        Versioned 16-feature schema (v1) with SHA-256 schema fingerprint
    models.py          Pure-NumPy IsolationForest & SoftmaxWorkloadModel (zero pickle)
    registry.py        Versioned JSON+NPZ registry, SHA-256 verification, rollback
    training.py        Chronological purged train/val/test pipeline (leakage-free)
  detect/
    signals.py         Traceable DetectionSignal contract
    process_analyzer.py Ancestry, unusual paths, risky command lines, workload-relative CPU abuse
    network_analyzer.py LOLBin egress, high-risk ports, fan-out, periodic beaconing
    temporal.py        Sustained anomaly window, CUSUM change-point, repetition, multi-stage sequences
    ml_detector.py     Local verified model inference + workload baseline fusion
  assistant/
    policy.py          GPU-only, VRAM (>= 3800 MB for Aurora-4B), and gaming workload barriers
    context.py         Read-only SafeContextBuilder with <UNTRUSTED_TELEMETRY> injection delimiters & hybrid prompt
    grounded.py        Zero-weight deterministic Q&A & proposal fallback (0 MB extra RAM/VRAM)
    installer.py       SHA-256-verified installer for pinned CUDA llama-server.exe + GGUF model
    worker.py          On-demand GPU child worker (--n-gpu-layers 999) + Win32 Job Object (KILL_ON_JOB_CLOSE)
    service.py         Unified AssistantService bridging governor, GPU worker, fallback, and ResponseEngine
  gui/
    desktop.py         On-demand borderless desktop window launcher (pywebview -> Edge --app -> browser)
    tray.py            Native Win32 Shell_NotifyIcon system tray controller (zero Qt/Electron bloat)
    static/            Bundled local web dashboard UI & Aurora logo
  response/
    policy.py          OBSERVE/ASSIST/AUTO gates, dynamic Windows OS + symlink/reparse allowlists, manual proposal separation
    actions.py         Fail-closed process suspend/resume, HMAC-authenticated quarantine vault + Win32 ACLs, TTL IP blocks
    audit.py           Append-only SHA-256 hash-chained audit trail (response_audit.jsonl)
    engine.py          Serialized approval, per-action undo, TTL expiry, durable emergency panic/reset switch
Core/                  SystemSnapshotV2 and Alert schemas
Data/                  Collector v2, WAL MetricsDB (7-day retention + 24h cmdline scrubbing), Module B FileMonitor, EventLog listener
installer/             Windows installer script (install_aurora.ps1, uninstall_aurora.ps1, Aurora.iss, aurora.ico)
scripts/               Scenarios, benchmarks, external ML training, Aurora-4B dataset generator/verifier/QLoRA + Aurora_4B_Colab.ipynb
aurora_cli.py          CLI entry point (ui, engine, stop, run, chat, llm, status, alerts, incidents, train, models, actions, mode, panic, approve, undo, audit, health)
aurora_desktop.py      Windowless primary Desktop & System Tray entrypoint for Aurora.exe
aurora_ui.py           Textual live terminal dashboard
Models/PROVENANCE.md   Audit record of removed legacy SIT-Py .pkl files & current artifact contract
```

---

## Requirements & Installation

- **OS:** Windows 10 or 11 (64-bit) for native filesystem, NVML, WMI, Event Log, and firewall capabilities. Portable unit tests also run on Linux CI.
- **Python:** 3.12 (64-bit).
- **Dependencies are separated by purpose:**
  - `requirements.txt` — pinned production runtime dependencies (pure NumPy inference + `pillow` for tray icons; **no pandas, scikit-learn, or PyTorch required at runtime**).
  - `requirements-train.txt` — optional offline tabular dataset preprocessing/comparison dependencies (`pandas`, `scikit-learn`).
  - `requirements-llm-train.txt` — optional GPU QLoRA fine-tuning dependencies (`torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`) for training Aurora-4B in an isolated CUDA env or Colab (never bundled into `Aurora.exe`).
  - `requirements-dev.txt` — development, testing, linting, typing, and PyInstaller packaging (`pytest`, `pytest-cov`, `ruff`, `mypy`, `pyinstaller`).

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

For development and tests:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```

---

## Running Aurora Locally

Invoke Aurora via either `python -m aurora` or `aurora_cli.py` (both share the exact same CLI):

```powershell
# Launch native Desktop GUI + background engine + Windows system tray (safe OBSERVE default)
.\.venv\Scripts\python.exe -m aurora ui
.\.venv\Scripts\python.exe -m aurora ui --tab assistant

# Run background defense engine headlessly (or with tray) and stop cleanly via loopback IPC
.\.venv\Scripts\python.exe -m aurora engine --mode observe
.\.venv\Scripts\python.exe -m aurora stop

# Launch Textual terminal dashboard or plain alert stream
.\.venv\Scripts\python.exe -m aurora run --mode observe
.\.venv\Scripts\python.exe -m aurora run --mode assist --tag compile
.\.venv\Scripts\python.exe -m aurora run --plain --quiet

# Inspect live status, health, alerts, and correlated incidents
.\.venv\Scripts\python.exe -m aurora status
.\.venv\Scripts\python.exe -m aurora health
.\.venv\Scripts\python.exe -m aurora alerts --limit 20
.\.venv\Scripts\python.exe -m aurora incidents --limit 20
.\.venv\Scripts\python.exe -m aurora incidents --inspect <incident-id-prefix>
```

### Training & Managing Local ML Models

Models are never shipped as untrusted `.pkl` binaries (see [Models/PROVENANCE.md](Models/PROVENANCE.md)). Train models locally from collected SQLite telemetry or a preprocessed CSV using chronological purged splits:

```powershell
# Train anomaly + workload models from Aurora's SQLite database
.\.venv\Scripts\python.exe -m aurora train --model-type all

# Or train from a CSV file
.\.venv\Scripts\python.exe -m aurora train --csv Data/datasets/aurora_resource_local.csv --model-type all

# List, SHA-256 verify, or roll back models
.\.venv\Scripts\python.exe -m aurora models list
.\.venv\Scripts\python.exe -m aurora models verify
.\.venv\Scripts\python.exe -m aurora models rollback anomaly_global
```

### Operating Modes, Approvals, Undo, and Audit Verification

```powershell
# Switch protection mode (OBSERVE | ASSIST | AUTO)
.\.venv\Scripts\python.exe -m aurora mode assist

# Inspect pending/executed actions, explicitly approve, or revert in one command
.\.venv\Scripts\python.exe -m aurora actions --limit 20
.\.venv\Scripts\python.exe -m aurora approve <action-id>
.\.venv\Scripts\python.exe -m aurora undo <action-id>

# Emergency kill-switch (forces OBSERVE, cancels pending actions, writes lock marker)
.\.venv\Scripts\python.exe -m aurora panic
.\.venv\Scripts\python.exe -m aurora panic --revert-active

# Inspect or cryptographically verify the SHA-256 hash-chained audit trail
.\.venv\Scripts\python.exe -m aurora audit --limit 25
.\.venv\Scripts\python.exe -m aurora audit --verify
```

### Conversational Assistant (GPU-Only On-Demand + Grounded Fallback)

Press **`a`** inside the dashboard (or run `aurora chat`) to open the dedicated Assistant console:

```powershell
# Standalone Assistant console (loads GPU LLM on open, unloads to 0 MB VRAM on /exit)
.\.venv\Scripts\python.exe -m aurora chat
.\.venv\Scripts\python.exe -m aurora chat --ask "Are there any active incidents?"

# Install, inspect, or SHA-256 verify the external GPU runtime (llama-server.exe + Aurora-4B or 3B Q4 GGUF)
.\.venv\Scripts\python.exe -m aurora llm status
.\.venv\Scripts\python.exe -m aurora llm install --server <path-or-https-url-to-llama-server-cuda.zip> --model <path-or-https-url-to-gguf>
.\.venv\Scripts\python.exe -m aurora llm verify
```

- **True 0 MB VRAM unload:** `llama-server.exe` runs as a child process attached to a Win32 Job Object (`KILL_ON_JOB_CLOSE`), offloading 100% of layers to VRAM (`--n-gpu-layers 999`). Closing the assistant (`Esc` / `/exit`), entering `gaming` workload, or hitting the idle timeout terminates the child process immediately so Windows + CUDA reclaim 100% of VRAM and worker RAM.
- **Hybrid grounded + general Q&A:** Live questions about this PC (processes, metrics, alerts, incidents) stay strictly grounded in `<UNTRUSTED_TELEMETRY>`, while general Windows/cybersecurity/tech questions are answered freely.
- **Custom Aurora-4B training pipeline:** Generate anonymized local or Gemini-distilled conversations ([scripts/generate_aurora_llm_dataset.py](scripts/generate_aurora_llm_dataset.py)), run automated `SafetyPolicy` + grounding verification ([scripts/verify_aurora_llm_dataset.py](scripts/verify_aurora_llm_dataset.py)), and fine-tune/export `Aurora-4B-Defender-Q4_K_M.gguf` locally ([scripts/train_aurora_4b_qlora.py](scripts/train_aurora_4b_qlora.py)) or with 1-click free Google Colab ([scripts/Aurora_4B_Colab.ipynb](scripts/Aurora_4B_Colab.ipynb) — [Open in Colab](https://colab.research.google.com/github/Fally00/Aurora-ML/blob/main/scripts/Aurora_4B_Colab.ipynb); full guide: [docs/AURORA_4B_TRAINING.md](docs/AURORA_4B_TRAINING.md)).
- **Grounded zero-weight fallback:** If no dedicated NVIDIA GPU is present, VRAM is low (`< 3800 MB`), workload is `gaming`, or the local LLM isn't installed yet, Aurora seamlessly answers using its zero-weight deterministic grounded assistant over live SQLite telemetry and incidents.
- **Propose-only safety:** Proposed fixes (e.g., quarantining a malicious file) always pass through `SafetyPolicy`, require explicit operator `/approve <id>`, remain reversible via `/undo <id>`, and are logged to the SHA-256 `response_audit.jsonl`.

### Dashboard Keys & Commands

| Key | Action |
|---|---|
| `a` | Open dedicated Assistant console (`Esc` closes & unloads GPU worker) |
| `q` | Quit and shut down cleanly |
| `Tab` / `↑` `↓` | Navigate panels and tables |
| `i` | Inspect latest incident explanation and timeline |
| `c` | Expand / shrink dashboard console pane |
| `n` / `d` | Mark selected alert normal / dismiss alert |
| `p` | Pause or resume dashboard refresh |
| `x` | Emergency panic disable (forces `OBSERVE`) |
| `:` or `/` | Focus the command bar (`Esc` to leave) |

Command-bar commands: `status`, `mode <observe|assist|auto>`, `panic`, `unpanic`, `incidents [n]`, `inspect [id]`, `actions [n]`, `approve <id>`, `reject <id>`, `undo <id>`, `models`, `health`, `workloads`, `alerts [n]`, `tag <idle|gaming|compile|browsing|stress>`, `filter <info|warn|crit|all>`, `normal [id]`, `dismiss [id]`, `pause`, `resume`, `clear`, `help`, `quit`.

---

## Detection & Safety Principles

1. **Workload-contextual evaluation:** Aurora classifies `idle`, `browsing`, `compile`, `gaming`, `stress`, or abstains to `unknown` when ambiguous. High CPU during `compile` is evaluated against the learned `compile` profile, not `idle`. `idle` has an explicit positive definition of low CPU, GPU, and network quietness.
2. **Anti-poisoning baseline guard & persistent drift freeze:** Observations carrying anomaly or `warning`/`critical` signals are rejected, extreme unflagged spikes (`|z| > 4.0`) are blocked by a probationary guard, and cumulative long-term drift automatically freezes updates for that workload (persisted across restarts) until an operator reviews or rolls back to a preserved trusted snapshot.
3. **No ML-only or synthetic-source remediation:** Incident confidence uses noisy-OR combination across independent telemetry sources (`process_behavior`, `network_behavior`, `file_monitor`, `event_log`, `ml_anomaly`, `baseline_deviation`, `temporal`). Statistical/ML-only incidents are capped at `<= 0.65`, and manual/assistant proposals (`assistant_proposal`, `operator_manual`) never count as telemetry corroboration and can never execute unattended in `AUTO`.
4. **Immutable OS allowlists & symlink/reparse defenses:** Critical Windows system and security processes (`lsass.exe`, `csrss.exe`, `svchost.exe`, `MsMpEng.exe`, `explorer.exe`, etc.), dynamically derived OS directories (`SystemRoot`, `ProgramFiles`, `ProgramData`, `SystemDrive\Boot|EFI`, Aurora's own paths), symlinks/junctions/reparse points, and loopback/private IPs are always denied independently by both `SafetyPolicy` and `ActionExecutor` / `QuarantineVault`.
5. **Fail-closed reversible containment & serialized panic:**
   - `suspend_process`: verifies live `create_time`, `name`, and `exe_path` fail-closed before both suspend and resume (prevents PID-reuse and `AccessDenied` bypasses).
   - `quarantine_file`: verifies pre- and post-move SHA-256, signs vault metadata with a per-vault HMAC-SHA256 key, applies restrictive Windows `icacls` / POSIX `0o700`/`0o600` ACLs, and requires exact canonical match against the authoritative `ActionRecord.target` on restore.
   - `block_endpoint`: named single-IP Windows Firewall rule with automatic TTL expiry.
   - Emergency panic (`panic`) is mutually serialized with `approve`, `undo`, `reset`, and execution, fails closed if durable persistence fails, cancels all pending actions, and reverts availability blocks (`suspend_process`, `block_endpoint`) without auto-releasing quarantined files.
6. **Priority-fair ingestion & sensitive telemetry hygiene:** Security alerts use a Priority 1 queue with durable SQLite spillover and 1:1 fair scheduling (preventing both spillover starvation and snapshot starvation). Process command lines undergo argument-aware credential redaction and 24-hour incident expiry scrubbing (`[EXPIRED]`).

---

## Measured Performance (Live Windows Multi-Workload Host)

Measured with `.\.venv\Scripts\python.exe -m scripts.benchmark_defender --multi-workload --seconds 8` on a 24-logical-CPU Windows 11 laptop (NVIDIA GeForce RTX 5050 Laptop GPU) with live NVML GPU telemetry and a 64-tree pure-NumPy Isolation Forest loaded while running external CPU and disk/RAM I/O load subprocesses:

| Phase | Mean CPU Overhead | Peak RSS | Collection Latency (mean / p95) | ML Inference (mean / max) | Dropped Events | Shutdown | Budget |
|---|---:|---:|---:|---:|---:|---:|---|
| `idle` | **0.066%** | **74.40 MB** | 17.5 ms / 25.8 ms | **0.258 ms** / 0.314 ms | 0 | 0.093 s | PASS |
| `cpu_burst` | **0.066%** | **74.72 MB** | 11.9 ms / 16.0 ms | **0.257 ms** / 0.319 ms | 0 | 0.125 s | PASS |
| `io_burst` | **0.082%** | **74.85 MB** | 15.4 ms / 16.0 ms | **0.253 ms** / 0.348 ms | 0 | 0.110 s | PASS |

Target budgets: `< 1.0%` normalized CPU overhead, `< 200 MB` peak `Aurora.exe` host RSS (GPU LLM worker RAM/VRAM tracked separately only while chat is open), `0` dropped events.

Re-run on your own machine or monitor a running PID with:

```powershell
.\.venv\Scripts\python.exe -m scripts.benchmark_defender --multi-workload --seconds 15
.\.venv\Scripts\python.exe -m scripts.overhead --pid <Aurora-PID> --minutes 5
```

### External Benchmark Training (`scripts/train_external_models.py`)

Honoring the leakage-free `train`/`validation`/`test` group splits from `Data/datasets/preprocessing_manifest.json` (40k sampled rows per split, saved as SHA-256-verified JSON+NPZ under `Data/models/external/`):

- **SWEAT Resource Classifier** (`cpu`/`disk`/`memory`, 476 held-out unseen benchmark runs): `61.4%` test accuracy, `0.613` test macro-F1 (val `58.5%` / `0.566`).
- **CICIDS-2017 Network Intrusion** (strictly split by capture file/day): `89.3%` validation accuracy (`0.886` macro-F1, `99.9%` attack recall on the validation day), dropping to `56.8%` on the completely unseen test day's attack profile — illustrating why file-grouped evaluation is essential instead of leaky random splits.

---

## Testing, Quality Checks & Packaging

```powershell
# Full unit, integration, and safety test suite with coverage
.\.venv\Scripts\python.exe -m pytest tests/ --cov=aurora --cov=Core --cov=Data --cov=aurora_cli --cov=aurora_ui --cov-report=term-missing

# Static checks
.\.venv\Scripts\python.exe -m ruff check aurora Core Data scripts aurora_cli.py aurora_ui.py config.py
.\.venv\Scripts\python.exe -m mypy

# Safe isolated Module B real filesystem notification scenarios
.\.venv\Scripts\python.exe -m scripts.run_scenarios --scenario watched-edit --scenario startup-executable --scenario bulk-copy

# Build fast --onedir Windows bundle (dist\Aurora\Aurora.exe + dist\Aurora\aurora-cli.exe)
.\build_aurora.ps1

# Install bundled Aurora locally (Start Menu shortcut + optional login tray startup)
.\installer\install_aurora.ps1
```

---

## Configuration & Runtime Paths

- `AURORA_MACHINE_ID`: sets the collector machine identifier (defaults to `laptop`; set to `auto` to use the host's `socket.gethostname()`).
- Source checkout runtime directory: `Data/` (SQLite DB in `Data/db/aurora_metrics.db`, rotating log `Data/db/aurora.log`, audit log `Data/db/response_audit.jsonl`, models `Data/models/`, profiles `Data/workload_profiles.json`, quarantine `Data/quarantine/`).
- Packaged `Aurora.exe` runtime directory: `%LOCALAPPDATA%\Aurora\Data`.
- Watcher rules: [Data/watcher_config.json](Data/watcher_config.json).

---

## Known Limitations, Threat Model & Roadmap

- **Integrity vs. authenticity (trust model):** SHA-256 model manifests and hash-chained `response_audit.jsonl` detect accidental corruption and partial tampering, but do **not** establish cryptographic authenticity against an attacker who already has write access to `Data/` (they could rewrite both files and recompute hashes). Asymmetric manifest signing, externally anchored audit checkpoints, and code-signed release binaries remain roadmap items.
- **ML generalization vs. host anomaly detection:** Local Isolation Forest + per-workload baselines detect host behavioral deviations (and never trigger remediation alone), whereas external benchmark classifiers (SWEAT resource / CICIDS-2017 unseen-day intrusion at `56.8%`) are research evaluations illustrating distribution shift—not drop-in intrusion classifiers.
- **Long-horizon hardware validation:** Live multi-workload benchmarks (`idle`, `cpu_burst`, `io_burst`) confirm CPU/RSS/latency budgets on Windows 11 + RTX 5050, while 10-minute sustained browsing/gaming/stress soak testing, elevated Windows Event Log / live `netsh` firewall verification, and isolated VM adversarial testing remain pending.
- **Per-host model calibration:** Local models in `Data/models/` are ignored by Git and trained per machine (`python -m aurora train`). Collect additional `browsing`, `gaming`, and `stress` sessions on your host to expand workload classification beyond the initial `idle`/`compile` calibration.
- **Kernel/ETW depth:** Aurora operates strictly in user space via `psutil`, `watchdog`, NVML, WMI, and Windows Event Log subscriptions (no kernel driver). Very short-lived (<1s) processes between poll ticks may be missed unless captured by Event Log or file watcher signals.
- **Git history cleanup:** Legacy `.pkl` binaries have been untracked/ignored; purging them from historical commits requires a coordinated `git filter-repo` rewrite by the repository owner.
