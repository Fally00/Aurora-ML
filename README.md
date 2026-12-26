<div align="center">

<img src="aurora/gui/static/logo.png" alt="Aurora-ML Logo" width="136" />

# AURORA-ML

**Local-First, Workload-Aware Windows Endpoint Defense & Autonomous Response Platform**

[![Release](https://img.shields.io/github/v/release/Fally00/Aurora-ML?style=flat-square&label=Release&color=0ea5e9)](https://github.com/Fally00/Aurora-ML/releases/latest)
[![CI](https://img.shields.io/github/actions/workflow/status/Fally00/Aurora-ML/ci.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=white)](https://github.com/Fally00/Aurora-ML/actions/workflows/ci.yml)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-0ea5e9?style=flat-square&logo=windows&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.12-1e293b?style=flat-square&logo=python&logoColor=38bdf8)
![Tests](https://img.shields.io/badge/Tests-220%20Passed-10b981?style=flat-square)
![Default Mode](https://img.shields.io/badge/Default%20Posture-OBSERVE%20(Safe)-0f172a?style=flat-square)
![ML Runtime](https://img.shields.io/badge/ML%20Runtime-Pure%20NumPy%20%7C%20Zero%20Pickle-6366f1?style=flat-square)
[![License](https://img.shields.io/badge/License-Apache--2.0-0ea5e9?style=flat-square)](LICENSE)

<br />

[Architecture](#system-architecture) &nbsp;&bull;&nbsp;
[Safety Model](#operating-modes--safety-invariants) &nbsp;&bull;&nbsp;
[Quick Start](#quick-start) &nbsp;&bull;&nbsp;
[Aurora-4B Assistant](#aurora-4b-on-demand-gpu-assistant) &nbsp;&bull;&nbsp;
[Benchmarks](#measured-performance) &nbsp;&bull;&nbsp;
[Validation Matrix](#validation-status-matrix) &nbsp;&bull;&nbsp;
[Threat Model](#threat-model-limitations--roadmap)

</div>

---

Aurora-ML is a self-contained, local-first Windows endpoint detection and response (EDR) platform designed around a strict operational principle: **understand what the machine is doing before deciding whether behavior is suspicious — and never allow an uncorroborated ML score to modify the host.**

It fuses 1 Hz system/GPU telemetry, OS filesystem notifications, Windows Event Log subscriptions, process/network lifecycle tracking, workload-contextual baselines, pure-NumPy local machine learning, multi-source incident correlation, reversible host containment, a native Desktop/Tray UI over authenticated loopback IPC, and an on-demand GPU-only conversational assistant (**Aurora-4B**).

| Idle CPU Overhead | Peak Host RSS | Mean ML Inference | Assistant Standby VRAM | Retention & Hygiene | Default Posture |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.066%`** *(budget `< 1.0%`)* | **`74.4 MB`** *(budget `< 200 MB`)* | **`0.258 ms`** *(pure NumPy)* | **`0 MB`** *(on-demand unload)* | **7d WAL / 24h cmdline scrub** | **`OBSERVE`** *(read-only)* |

> [!IMPORTANT]
> **Safe by Default:** Aurora boots in **`OBSERVE`** mode and performs zero host modifications unless an operator explicitly enables `ASSIST` (human approval required per action) or `AUTO` (multi-source corroborated, allowlist-checked, reversible containment only). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full lifecycle and thread-ownership guarantees.

---

## System Architecture

```mermaid
flowchart LR
    subgraph SENSORS["1. Telemetry & Sensors"]
        COL["Collector v2 (1 Hz)<br/>CPU · RAM · Disk · Net · NVML GPU"]
        FM["Module B FileMonitor<br/>OS Watchdog · Scratch Suppression"]
        EL["Windows Event Log<br/>1102 · 104 · 7045 · 4697 · 4698 · 5001"]
        PN["Process & Network Trackers<br/>PPID Ancestry · SHA-256 · Redacted Cmdline"]
    end

    subgraph ENGINE["2. Priority-Fair DefenseEngine"]
        Q1["Priority 1: Security Alerts<br/>RAM Queue + Durable SQLite Spillover"]
        Q2["Priority 2: Telemetry Snapshots<br/>1:1 Fair Spillover & Anti-Starvation"]
        WL["Workload & Baseline Engine<br/>6 Classes · Probationary Guard · Drift Freeze"]
        ML["Detection & Correlation<br/>Pure-NumPy IForest · Temporal · Noisy-OR"]
    end

    subgraph RESPONSE["3. Policy & Reversible Containment"]
        POL["SafetyPolicy<br/>Dynamic OS Roots · Symlink/Reparse Guard"]
        RESP["Serialized ResponseEngine<br/>Per-Action Locks · Durable Panic/Reset"]
        EXEC["Fail-Closed ActionExecutor<br/>PID Identity · HMAC Vault · TTL Firewall"]
        AUD["SHA-256 Hash-Chained Audit Log"]
    end

    subgraph INTERFACES["4. Operator Surfaces"]
        IPC["Loopback IPC (127.0.0.1 Bearer)<br/>Desktop GUI · Win32 Tray · Thin CLI"]
        LLM["Aurora-4B Assistant<br/>GPU-Only Worker · Win32 Job Object · Grounded Fallback"]
    end

    COL --> Q2
    FM --> Q1
    EL --> Q1
    PN --> ENGINE
    Q1 --> ML
    Q2 --> WL --> ML
    ML --> POL --> RESP --> EXEC --> AUD
    ENGINE <--> IPC
    IPC <--> LLM
    LLM -. "Propose-Only (SafetyPolicy)" .-> RESP
```

<details>
<summary><strong>Repository Layout &amp; Component Ownership</strong></summary>

```text
aurora/
  __main__.py          python -m aurora entry point
  health.py            Thread-safe component health & staleness registry
  engine.py            Priority-aware DefenseEngine (SQLite alert spillover, fair scheduling, synchronized lifecycle)
  ipc.py               Authenticated 127.0.0.1 loopback HTTP + SSE server, 60-sample ring buffer, thin RPC client
  incidents.py         Entity-graph correlator, noisy-OR scoring, SQLite incident store, explanations
  telemetry/
    win_procs.py       Single-call Windows NtQuerySystemInformation snapshotter (~5-8 ms vs O(N^2) psutil fallback)
    process_tracker.py Process lifecycle, PPID ancestry, LRU SHA-256 exe cache, argument-aware cmdline redaction
    network_tracker.py Active inet sockets, durations, external endpoint ownership
  workload/
    classifier.py      6-class workload classifier (idle/browsing/compile/gaming/stress/unknown) + hysteresis
    profiles.py        EWMA + MAD baselines, probationary drift guard, persistent trusted snapshots & drift freeze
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
    policy.py          GPU-only, VRAM (>= 3000 MB for Aurora-4B), and gaming workload barriers
    context.py         Read-only SafeContextBuilder with <UNTRUSTED_TELEMETRY> injection delimiters & hybrid prompt
    grounded.py        Zero-weight deterministic Q&A & proposal fallback (0 MB extra RAM/VRAM)
    installer.py       SHA-256-verified installer for pinned Vulkan/CUDA llama-server.exe + GGUF model
    worker.py          Serialized single-instance GPU worker (--n-gpu-layers 999 --parallel 1 --flash-attn on --cache-type-k/v q8_0) + Win32 Job Object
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
Data/                  Collector v2, WAL MetricsDB (7-day retention + 24h cmdline scrub), Module B FileMonitor, EventLog listener
installer/             Windows installer (install_aurora.ps1, uninstall_aurora.ps1, Aurora.iss, aurora.ico)
scripts/               Scenarios, benchmarks, external ML training, Aurora-4B dataset/verifier/QLoRA + Aurora_4B_Colab.ipynb
aurora_cli.py          CLI entry point (ui, engine, stop, run, chat, llm, status, alerts, incidents, train, models, actions, mode, panic, approve, undo, audit, health)
aurora_desktop.py      Windowless primary Desktop & System Tray entrypoint for Aurora.exe
aurora_ui.py           Textual live terminal dashboard
Models/PROVENANCE.md   Audit record of removed legacy .pkl files & current JSON+NPZ artifact contract
```

</details>

---

## Operating Modes & Safety Invariants

| Mode | Telemetry & Baselines | Incidents & Explanations | Host Containment | Human Approval |
| :--- | :---: | :---: | :--- | :--- |
| **`OBSERVE`** *(default)* | Active | Active | **Never modifies host** | N/A |
| **`ASSIST`** | Active | Active | Queues reversible proposals | **Mandatory per action** |
| **`AUTO`** | Active | Active | Strictly multi-source (`>= 2` independent sources, confidence `>= 0.85`) | Downgrades to approval if uncertain |

### Hardened Security Invariants

1. **No ML-Only or Fabricated-Source Remediation:** Statistical/ML-only incidents are strictly capped at confidence `<= 0.65` and never trigger host actions. Assistant and manual proposals (`assistant_proposal`, `operator_manual`) never count as telemetry corroboration and can never execute unattended in `AUTO`.
2. **Independent Defense-in-Depth Enforcement:** Both `SafetyPolicy` and `ActionExecutor` / `QuarantineVault` independently enforce immutable Windows process allowlists (`lsass.exe`, `csrss.exe`, `svchost.exe`, `MsMpEng.exe`, `explorer.exe`, PID `<= 4`, Aurora self), dynamically derived OS directories (`SystemRoot`, `ProgramFiles`, `ProgramData`, `SystemDrive\Boot|EFI`), symlinks/junctions/Win32 reparse points, and loopback/private IPs.
3. **Fail-Closed Process Identity Verification:** `suspend_process` and `undo` (`resume`) verify live `create_time`, `name`, and normalized `exe_path` fail-closed. PID reuse or `AccessDenied` aborts immediately without touching the process.
4. **Authenticated Quarantine Vault & Restore Integrity:** `quarantine_file` verifies `(st_ino, st_dev, st_size, st_mtime_ns)` pre-move and checks post-move SHA-256, signs canonical metadata with a 32-byte per-vault HMAC-SHA256 key (`meta_hmac`), applies restrictive Windows `icacls` / POSIX `0o700`/`0o600` ACLs, and requires exact canonical match against the authoritative `ActionRecord.target` before restoring.
5. **Serialized Panic, Reset, Approval & Undo:** `emergency_disable()`, `reset_emergency_disable()`, `approve_action()`, `reject_action()`, `undo_action()`, and `_execute_and_record()` share consistent `_exec_lock` + per-action locking. Panic cancels **all** pending DB rows (no row cap), fails closed if durable marker persistence fails, and automatically reverts availability blocks (`suspend_process`, `block_endpoint`) while keeping quarantined files vaulted.
6. **Priority-Fair Ingestion & Sensitive Telemetry Hygiene:** Security alerts enter a dedicated Priority 1 queue with durable SQLite spillover (`defense_alert_spillover`), decode-before-delete semantics, and 1:1 fair scheduling alongside snapshot anti-starvation. Process command lines undergo argument-aware credential redaction and 24-hour incident expiry scrubbing (`[EXPIRED]`).
7. **Workload-Aware Anti-Poisoning & Persistent Drift Freeze:** Suspicious ticks and unflagged spikes (`|z| > 4.0`) are blocked from updating mature baselines. Cumulative long-term drift automatically freezes that workload's learning, persists `frozen_workloads` across restarts, and supports durable rollback to preserved trusted snapshots.

---

## Quick Start

### Download & Install on Windows (No Python Required)

Anyone on **Windows 10 / 11 (64-bit)** can install and run Aurora independently from [GitHub Releases](https://github.com/Fally00/Aurora-ML/releases/latest):

1. **Windows Installer (Recommended):** Download and run **`Aurora-Setup-2.0.1.exe`** from the [latest release](https://github.com/Fally00/Aurora-ML/releases/latest) (creates Start Menu shortcuts, adds `aurora-cli` to `PATH`, optional tray autostart, and standard Windows uninstaller).
2. **One-Line PowerShell Installer (SHA-256 Verified):**
   ```powershell
   irm https://raw.githubusercontent.com/Fally00/Aurora-ML/main/installer/get-aurora.ps1 | iex
   ```
3. **Portable ZIP:** Download **`Aurora-2.0.1-win64-portable.zip`**, verify against `SHA256SUMS.txt`, extract anywhere, and run `Aurora.exe` (or `.\install_aurora.ps1`).

> Aurora always launches in safe **`OBSERVE`** mode with **`0 MB` GPU VRAM** used until you open **Aurora-4B Chat**.

### Run from Source (Developers)

- **OS:** Windows 10 / 11 (64-bit) for native filesystem, NVML, WMI, Event Log, Win32 tray, and firewall capabilities. Portable unit tests also run on Linux CI.
- **Python:** 3.12 (64-bit).

| File | Scope |
| :--- | :--- |
| `requirements.txt` | Pinned production runtime dependencies (pure NumPy inference + `pillow`; **no pandas, scikit-learn, or PyTorch**). |
| `requirements-train.txt` | Optional offline tabular dataset preprocessing & external comparison (`pandas`, `scikit-learn`). |
| `requirements-llm-train.txt` | Optional GPU QLoRA fine-tuning stack (`torch`, `transformers`, `peft`, `bitsandbytes`, `datasets`) — never bundled into `Aurora.exe`. |
| `requirements-dev.txt` | Testing, coverage, linting, static typing, and PyInstaller packaging (`pytest`, `ruff`, `mypy`, `pyinstaller`). |

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Launching Desktop GUI, Engine, CLI & Response Controls

```powershell
# Native Desktop GUI + background engine + Windows system tray (safe OBSERVE default)
.\.venv\Scripts\python.exe -m aurora ui
.\.venv\Scripts\python.exe -m aurora ui --tab assistant

# Background engine & clean loopback IPC shutdown
.\.venv\Scripts\python.exe -m aurora engine --mode observe
.\.venv\Scripts\python.exe -m aurora stop

# Textual terminal dashboard or plain alert stream
.\.venv\Scripts\python.exe -m aurora run --mode observe
.\.venv\Scripts\python.exe -m aurora run --mode assist --tag compile
.\.venv\Scripts\python.exe -m aurora run --plain --quiet

# Operational inspection
.\.venv\Scripts\python.exe -m aurora status
.\.venv\Scripts\python.exe -m aurora health
.\.venv\Scripts\python.exe -m aurora alerts --limit 20
.\.venv\Scripts\python.exe -m aurora incidents --inspect <incident-id-prefix>
```

<details>
<summary><strong>Model Lifecycle, Containment, Audit &amp; TUI Command Reference</strong></summary>

```powershell
# Train local pure-NumPy anomaly & workload models (chronological purged splits, zero pickle)
.\.venv\Scripts\python.exe -m aurora train --model-type all
.\.venv\Scripts\python.exe -m aurora models list
.\.venv\Scripts\python.exe -m aurora models verify
.\.venv\Scripts\python.exe -m aurora models rollback anomaly_global

# Mode switching, operator approval, one-command undo, panic, and SHA-256 audit chain verification
.\.venv\Scripts\python.exe -m aurora mode assist
.\.venv\Scripts\python.exe -m aurora actions --limit 20
.\.venv\Scripts\python.exe -m aurora approve <action-id>
.\.venv\Scripts\python.exe -m aurora undo <action-id>
.\.venv\Scripts\python.exe -m aurora panic --revert-active
.\.venv\Scripts\python.exe -m aurora audit --verify
```

**Textual Dashboard Keys:** `a` Assistant (`Esc` closes & unloads GPU worker) · `q` Quit · `Tab`/`↑`/`↓` Navigate · `i` Inspect incident · `c` Expand console · `n`/`d` Mark normal / Dismiss alert · `p` Pause · `x` Emergency panic · `:`/`/` Command bar.

**Command Bar:** `status`, `mode <observe|assist|auto>`, `panic`, `unpanic`, `incidents [n]`, `inspect [id]`, `actions [n]`, `approve <id>`, `reject <id>`, `undo <id>`, `models`, `health`, `workloads`, `alerts [n]`, `tag <idle|gaming|compile|browsing|stress>`, `filter <info|warn|crit|all>`, `normal [id]`, `dismiss [id]`, `pause`, `resume`, `clear`, `help`, `quit`.

</details>

---

## Aurora-4B: On-Demand GPU Assistant

Aurora embeds a **GPU-only, zero-standby-VRAM** conversational defense advisor (`Aurora-4B-Defender-Q4_K_M.gguf`, ~2.38 GB Q4_K_M weights / **~2.7 GB** active VRAM on an 8 GB NVIDIA RTX 5050, **4.8s** cold load, **~1.9s** reply latency) with an automatic zero-weight deterministic fallback.

- **True `0 MB` VRAM Unload:** `llama-server.exe` runs as a single serialized child process attached to a **Win32 Job Object (`KILL_ON_JOB_CLOSE`)** with `--n-gpu-layers 999 --parallel 1 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0 --reasoning off`. Clicking **Release VRAM**, switching away from chat, entering a `gaming` workload, or hitting the idle timeout terminates the worker in `< 1s` so Windows + GPU drivers reclaim 100% of VRAM and RAM.
- **Hardware & Workload Barriers:** Requires a dedicated NVIDIA GPU with `>= 3000 MB` free VRAM and blocks GPU loading during `gaming`. Otherwise seamlessly answers in grounded zero-weight mode over live SQLite telemetry and incidents.
- **Smart General-vs-Host Prompt Routing (`4096` ctx / `512` reply tokens):** General questions (everyday chat, coding, writing, math, science, general tech) run with a clean general assistant prompt (`GENERAL_SYSTEM_PROMPT`) for natural, fast answers with zero telemetry reflex. Live questions about *this PC*, processes, alerts, incidents, or security automatically attach strictly budgeted, sanitized `<UNTRUSTED_TELEMETRY>` JSON with automatic compact retry on overflow.
- **Works With Aurora-4B or Any Compatible GGUF:** Verified with custom `Aurora-4B-Defender-Q4_K_M.gguf` as well as any `llama.cpp`-compatible instruct `.gguf` (e.g., `Qwen3-4B/8B`, `Qwen2.5-3B/7B`, `Llama-3.1/3.2`, `Gemma-3-4B`, `Phi-4-mini`).
- **Propose-Only Boundary:** The assistant has zero shell or filesystem access. Containment suggestions emit structured `PROPOSAL:` JSON validated deterministically by `SafetyPolicy` and held for explicit operator `/approve <id>`.

```powershell
# 1-command install of pinned Vulkan llama-server.exe + Aurora-4B-Defender-Q4_K_M.gguf (SHA-256 verified)
aurora-cli llm install

# Standalone Assistant console (loads GPU worker on open, unloads to 0 MB VRAM on /exit)
.\.venv\Scripts\python.exe -m aurora chat
.\.venv\Scripts\python.exe -m aurora chat --ask "Are there any active incidents?"

# Inspect, verify, or install a different custom GGUF model
.\.venv\Scripts\python.exe -m aurora llm status
.\.venv\Scripts\python.exe -m aurora llm verify
.\.venv\Scripts\python.exe -m aurora llm install --model <path-or-https-url-to-any.gguf> --model-name <Model.gguf>
```

**Pre-trained Weights on Hugging Face:** [`Fally00/Aurora-4B-Defender-GGUF`](https://huggingface.co/Fally00/Aurora-4B-Defender-GGUF) (`Aurora-4B-Defender-Q4_K_M.gguf`, 2.33 GB, Apache-2.0, pinned SHA-256 `40407f1f8334f55018120056639d91edc38fd5468c32c65fe9bcb0d34510bce3`). Or install with one click inside the Desktop App under **Models & Health → Local GPU LLM Runtime**.

### Training Custom Aurora-4B Weights

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Fally00/Aurora-ML/blob/main/scripts/Aurora_4B_Colab.ipynb)

1. **Generate & verify training data** ([generate_aurora_llm_dataset.py](scripts/generate_aurora_llm_dataset.py), [verify_aurora_llm_dataset.py](scripts/verify_aurora_llm_dataset.py)) — validates every conversation against `SafetyPolicy` and splits into leakage-free `train.jsonl` / `val.jsonl` / `test.jsonl`.
2. **Fine-tune & export `Q4_K_M` GGUF** via the 1-click Colab T4/L4 notebook ([scripts/Aurora_4B_Colab.ipynb](scripts/Aurora_4B_Colab.ipynb)) or local CUDA CLI ([scripts/train_aurora_4b_qlora.py](scripts/train_aurora_4b_qlora.py)). Full instructions: [docs/AURORA_4B_TRAINING.md](docs/AURORA_4B_TRAINING.md).

---

## Measured Performance

Measured on a 24-logical-CPU Windows 11 laptop (**NVIDIA GeForce RTX 5050 Laptop GPU**) with live NVML telemetry and a 64-tree pure-NumPy Isolation Forest loaded (`python -m scripts.benchmark_defender --multi-workload --seconds 8`):

| Workload Phase | Mean CPU Overhead | Peak RSS | Collection Latency (mean / p95) | ML Inference (mean / max) | Dropped Events | Shutdown | Budget |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`idle`** | **0.066%** | **74.40 MB** | 17.5 ms / 25.8 ms | **0.258 ms** / 0.314 ms | 0 | 0.093 s | **PASS** |
| **`cpu_burst`** | **0.066%** | **74.72 MB** | 11.9 ms / 16.0 ms | **0.257 ms** / 0.319 ms | 0 | 0.125 s | **PASS** |
| **`io_burst`** | **0.082%** | **74.85 MB** | 15.4 ms / 16.0 ms | **0.253 ms** / 0.348 ms | 0 | 0.110 s | **PASS** |

### External Benchmark Evaluation (`scripts/train_external_models.py`)

Evaluated under strict leakage-free group splits (`Data/datasets/preprocessing_manifest.json`, 40k sampled rows per split, saved as SHA-256-verified JSON+NPZ):

- **SWEAT Resource Classifier** (`cpu` / `disk` / `memory`, 476 unseen runs): `61.4%` test accuracy, `0.613` macro-F1 (val `58.5%` / `0.566`).
- **CICIDS-2017 Network Intrusion** (cleaned capture-day group split, `Data/datasets/external_training_report.json`; **288,602** corrupted `'nan'` rows dropped from `Thursday-WorkingHours-Morning-WebAttacks`):
  - **Validation** (`Tuesday-WorkingHours`, unseen `brute_force`, 39,999 sample / 1,970 attack): `70.9%` accuracy, `0.447` macro-F1, `21.4%` attack recall, `4.0%` attack precision, **`26.6%` benign FPR**.
  - **Test** (`Friday-WorkingHours-Afternoon-DDos`, unseen `ddos`, 26,666 sample / 14,403 attack): `72.5%` accuracy, `0.724` macro-F1, **`62.4%` attack recall**, **`82.4%` attack precision**, **`15.7%` benign FPR**.
  - *(History note: an earlier revision scored `0.0` attack recall / `0.362` macro-F1 / `43.2%` benign FPR because 288,602 `'nan'` rows were mislabeled as `"attack"` and a filename-hash split placed the 36-attack Infiltration file as the entire test set. Both bugs are now fixed in `scripts/preprocess_datasets.py` and `scripts/train_external_models.py`.)* This offline linear softmax model is **not** used in Aurora's live endpoint detection pipeline.

---

## Validation Status Matrix

| Subsystem | Implemented | Automated Tests | Host Validated (Windows 11) | Remaining Validation |
| :--- | :---: | :--- | :--- | :--- |
| WAL Storage, Thread Ownership, 7d Retention & 24h Cmdline Scrub | Yes | Concurrency, SQL validation, retention | Yes | Multi-day rollover soak |
| Collector v2 + NVML GPU + Windows ACPI Thermal / LHM WMI | Yes | Unit + degraded fallback | Live RTX 5050 NVML + native Windows ACPI thermal verified | 10-min multi-workload soak |
| Process/Network Trackers + Single-Call `NtQuerySystemInformation` + Cmdline Redaction | Yes | Redaction, lifecycle, PID reuse, Win32 snapshot | Live (`~5 ms` steady poll) | Elevated network soak |
| Module B Watchdog File Monitor + Event Log Listener | Yes | Scratch suppression, delete-burst, mocked Win32 logs | Real Windows scenario runner | Elevated Event Log soak |
| Workload Engine + Probationary Guard + Persistent Drift Freeze | Yes | Drift freeze across restarts, rollback | Live benchmark ticks | Labeled 5-workload recordings |
| Local Pure-NumPy ML + SHA-256 Registry + Purged Splits | Yes | Tamper/pickle rejection, rollback | `0.26 ms` mean inference | Multi-day host calibration |
| Priority-Fair DefenseEngine (SQLite Alert Spillover + Anti-Starvation) | Yes | Spillover fairness, stuck-worker timeout | SQLite persistence + IPC | Adversarial red-team VM |
| Response Engine + HMAC Vault + Fail-Closed Identity + Serialized Panic | Yes | Adversarial suite (`220 passed`) | Live quarantine vault + Win32 ACLs | Elevated live `netsh` + VM red-team |
| Desktop GUI, Win32 Tray, Loopback IPC (Admin takeover + async LLM verify), Textual TUI, `--onedir` Bundle | Yes | IPC auth, slim CLI, CI Windows & Linux | `dist\Aurora\Aurora.exe` + `aurora-cli.exe` | Code-signed release distribution |
| Aurora-4B GPU Assistant & QLoRA/Colab Pipeline | Yes | SafetyPolicy dataset gate, single-spawn lock, Win32 Job Object | Live `Aurora-4B-Defender-Q4_K_M.gguf` on RTX 5050 (`2.7 GB` VRAM, `~1.9s` replies, `0 MB` unload) | Extended multi-hour chat soak |

---

## Testing, CI & Windows Packaging

```powershell
# Full unit, integration, and adversarial safety suite with coverage (CI minimum: 65%)
.\.venv\Scripts\python.exe -m pytest tests/ --cov=aurora --cov=Core --cov=Data --cov=aurora_cli --cov=aurora_ui --cov-report=term-missing

# Static analysis
.\.venv\Scripts\python.exe -m ruff check aurora Core Data scripts aurora_cli.py aurora_ui.py config.py
.\.venv\Scripts\python.exe -m mypy

# Safe isolated real Windows filesystem notification scenarios
.\.venv\Scripts\python.exe -m scripts.run_scenarios --scenario watched-edit --scenario startup-executable --scenario bulk-copy

# Build fast --onedir Windows bundle (dist\Aurora\Aurora.exe + dist\Aurora\aurora-cli.exe)
.\build_aurora.ps1

# Install locally (Start Menu shortcut + optional login tray startup)
.\installer\install_aurora.ps1
```

**Runtime Paths:** Source checkouts write to `Data/` (`Data/db/aurora_metrics.db`, `Data/db/response_audit.jsonl`, `Data/models/`, `Data/workload_profiles.json`, `Data/quarantine/`). Packaged builds write to `%LOCALAPPDATA%\Aurora\Data`. Set `AURORA_MACHINE_ID=auto` to derive the machine identifier from `socket.gethostname()`.

---

## Threat Model, Limitations & Roadmap

- **Integrity vs. Authenticity:** SHA-256 model manifests, hash-chained `response_audit.jsonl`, and per-vault HMAC keys detect corruption and unauthenticated tampering, but do **not** establish cryptographic authenticity against an adversary who already holds local write/SYSTEM privileges on the host (they could modify files and keys alike). Asymmetric code/manifest signing, externally anchored audit checkpoints, and signed release installers remain roadmap items.
- **ML Detection vs. Intrusion Classification:** Local Isolation Forest + workload baselines flag behavioral deviations (and never trigger host remediation alone). External benchmark classifiers (SWEAT / CICIDS-2017) are research evaluations demonstrating unseen-day distribution shift, not production intrusion signatures.
- **User-Space Scope:** Aurora operates strictly in user space via `psutil`, `watchdog`, NVML, WMI, and Windows Event Log subscriptions (no kernel driver / ETW). Sub-second transient processes between poll ticks require Event Log (`4688`) or file-watcher corroboration.
- **Pre-Production Hardware Validation:** Keep `OBSERVE` as your default posture on daily-driver machines until long-horizon multi-workload soak testing, elevated live `netsh` / Event Log verification, and isolated VM adversarial testing are completed.
- **Git History Hygiene:** Legacy `.pkl` binaries are removed and blocked by CI; purging them from historical Git commits requires a coordinated `git filter-repo` rewrite by the repository owner.

---

## License

Licensed under the [Apache License, Version 2.0](LICENSE) — **Copyright 2026 Rayan Hisham (Fally00)**. See [NOTICE](NOTICE) for attribution requirements.

Anyone who uses, modifies, or redistributes Aurora-ML must retain the copyright notice, `LICENSE`, and `NOTICE` file, and clearly mark modified files. The companion **Aurora-4B** weights on [Hugging Face](https://huggingface.co/Fally00/Aurora-4B-Defender-GGUF) are likewise licensed under Apache-2.0.
