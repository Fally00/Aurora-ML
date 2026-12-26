# Changelog

All notable changes to **Aurora-ML** are documented in this file.

## [2.1.0] - 2026-12-26

### Security & Reliability (Phase 1)
- **Fixed IPC `ActionRecord` crash (`aurora/ipc.py`):** Fixed `timestamp`, `reversible`, and `result` field mismatches in `build_state_payload()` that froze the Desktop UI on `Starting / Reconnecting...` whenever `response_actions` contained rows.
- **Locked down `/api/llm/install` & pinned `llama-server.exe` SHA-256:** Custom URLs/paths/hashes are now CLI-only (`aurora-cli llm install`), and downloads are staged & verified before replacing existing files.
- **Admin DLL-hijack protection (`aurora/assistant/worker.py`):** Fail-closed Windows DACL inspection refuses to launch `llama-server.exe` as Administrator from user-writable folders.
- **Hardened `AUTO` gate & process allowlist:** Only independent non-statistical telemetry sources count toward `min_sources_for_auto` (preventing `network_behavior + temporal` echoes from auto-suspending processes); `NetworkBehaviorAnalyzer` now attaches `create_time`/`exe_sha256` and `AUTO` requires `create_time` for `suspend_process`; added `aurora-cli.exe` and `llama-server.exe` to protected binaries; scoped system filename allowlists to verified OS paths so user-path masquerades cannot evade containment.

### Capabilities & ML Hygiene (Phase 2)
- **Read-only system status tools for Aurora-4B (`aurora/assistant/status_tools.py`):** Ask about startup/persistence (`HKCU`/`HKLM` Run keys + Startup folder), listening TCP ports, network adapters, disk volumes, core Windows services, firewall/Defender status, battery/uptime, and sensor health/audit-chain integrity — cached, bounded, and zero-shell.
- **Authenticode & AUTO blast-radius guards:** Added cached Windows `WinVerifyTrust` verification (`aurora/response/authenticode.py`) so validly signed binaries downgrade from `AUTO` to operator approval; added rolling rate limit (`2` auto actions per `600s`) and failure/revert circuit breaker (`3` consecutive auto failures/reverts trip emergency disable).
- **Fixed CICIDS-2017 `'nan'` corruption & split (`scripts/preprocess_datasets.py`, `scripts/train_external_models.py`):** Dropped `288,602` corrupted `'nan'` rows previously mislabeled as `"attack"` and switched to balanced unseen-day holdouts (`Tuesday-WorkingHours` validation, `Friday-WorkingHours-Afternoon-DDos` test) with explicit `benign_fpr` reporting (`README.md`).

## [2.0.1] - 2026-12-23

### Added
- **1-Click Aurora-4B Installation (Hugging Face + SHA-256 Pinned):** Wired [`Fally00/Aurora-4B-Defender-GGUF`](https://huggingface.co/Fally00/Aurora-4B-Defender-GGUF) (`Aurora-4B-Defender-Q4_K_M.gguf`, pinned SHA-256 `40407f1f...`) and pinned Vulkan `llama-server.exe` (`llama.cpp b13661`) as the built-in default in `LLMInstaller`, `aurora-cli llm install`, and the Desktop GUI (**Models & Health -> 1-Click Install Aurora-4B**).

## [2.0.0] - 2026-12-23

### Highlights
- **Workload-Aware Autonomous Endpoint Defense Engine:** Full 6-class workload classifier (`idle`, `browsing`, `compile`, `gaming`, `stress`, `unknown`), EWMA + MAD baselines with probationary anti-poisoning, persistent trusted snapshots, and automatic long-term drift freeze across restarts.
- **Zero-Pickle Pure-NumPy Local ML:** 16-feature versioned schema (`v1`), pure-NumPy Isolation Forest & Softmax workload models, chronological purged train/val/test pipeline, and SHA-256-verified JSON+NPZ model registry with rollback.
- **Incident Intelligence & Reversible Autonomous Response:** Multi-source entity-graph correlation, noisy-OR confidence scoring, explainable timelines, `OBSERVE` / `ASSIST` / `AUTO` operating modes, fail-closed process identity verification (`create_time`, `name`, `exe_path`), HMAC-SHA256-authenticated quarantine vault with Windows `icacls` ACLs & symlink/reparse-point defense, serialized emergency panic/reset, and hash-chained `response_audit.jsonl`.
- **Priority-Fair Telemetry & Storage:** WAL SQLite with thread-owned connections, 7-day rollover, 24-hour command-line expiry scrubbing, argument-aware credential redaction, single-call `NtQuerySystemInformation` process snapshotter, Priority 1 alert queue with durable SQLite spillover, and 1:1 fair scheduling.
- **Aurora-4B On-Demand GPU Assistant:** Local GPU-only `llama-server.exe` worker (`--n-gpu-layers 999`, Win32 Job Object `KILL_ON_JOB_CLOSE`, true `0 MB` VRAM unload on close/gaming/idle), smart general-vs-host prompt routing (answers general questions naturally and grounds live host questions in strictly budgeted `<UNTRUSTED_TELEMETRY>`), automatic compact retry on context overflow, propose-only containment boundary, and support for any `llama.cpp`-compatible GGUF model plus 1-click Colab QLoRA fine-tuning (`scripts/Aurora_4B_Colab.ipynb`).
- **Native Windows Desktop App & Independent Distribution:** Fast `--onedir` bundle (`Aurora.exe` + `aurora-cli.exe`), Win32 System Tray, authenticated loopback HTTP/SSE dashboard, Inno Setup installer (`Aurora-Setup-2.0.0.exe`), portable ZIP archive, SHA-256-verified one-line PowerShell installer (`installer/get-aurora.ps1`), and automated GitHub Releases workflow (`.github/workflows/release.yml`).
