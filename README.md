# Aurora

Aurora is a passive system telemetry and file/Event Log watcher in the SIT-Py repository. Its Textual terminal app displays live system measurements and alerts; telemetry and observations are stored in SQLite. It does not execute, modify, quarantine, or delete watched files, and it does not automatically remediate anything.


## Project status

| Phase | Status |
|---|---|
| 1. Repository cleanup | Legacy SIT-Py ML code removed. |
| 2. Collector v2 and SQLite telemetry | Implemented with mocked tests. Real 10-minute sensor acceptance on target hardware is pending. |
| 3. Module B file and Event Log monitor | Implemented with rule, storage, and mocked Event Log tests. |
| 4. CLI and packaging | Textual dashboard, plain CLI mode, and one-file PyInstaller build. |
| 5. Tests and evaluation tools | Automated tests cover the Textual pilot, CLI lifecycle, collector, monitor, storage, and evaluation scripts. Live sensor acceptance and overhead measurements are still pending. |

Aurora does not include an ML detector yet.

## Requirements

- Windows 10 or 11, 64-bit, for filesystem notifications and the packaged executable.
- Python 3.12 64-bit is recommended.
- Install the runtime packages from `requirements.txt`.
- NVIDIA GPU measurements require an installed NVIDIA driver. Run `python -m Data.verify_nvml` to inspect NVML access. CPU package temperature and clocks are optional and require LibreHardwareMonitor running with its WMI interface enabled.
- Administrator rights are only needed for Windows Event Log clear subscriptions (Security event 1102 and System event 104). File watching and telemetry continue without elevation; one warning is logged when Event Log access is unavailable.

## Install

From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If the Python launcher command differs on your machine, create the virtual environment with your Python 3.12 executable and use `.venv\Scripts\python.exe` for the remaining commands.

## Run Aurora

Start telemetry collection, Module B monitoring, and the live Textual
terminal dashboard with:

```powershell
.\.venv\Scripts\python.exe aurora_cli.py
```

The default `run` command shows a live dashboard with CPU, GPU, memory, disk,
network, top processes, an alerts table, and a console command pane. Widgets
refresh once per second from SQLite.
The collector and Module B watcher run in the background; Module B startup
failure does not stop telemetry.

Available commands:

```powershell
.\.venv\Scripts\python.exe aurora_cli.py            # dashboard (default)
.\.venv\Scripts\python.exe aurora_cli.py run --tag gaming
.\.venv\Scripts\python.exe aurora_cli.py run --plain # headless, one alert per line
.\.venv\Scripts\python.exe aurora_cli.py alerts --limit 20
.\.venv\Scripts\python.exe aurora_cli.py status
```

Dashboard keys and commands:

| Key | Action |
|-----|--------|
| q | Quit and shut down cleanly |
| Tab | Cycle focus between panels |
| ↑ / ↓ | Move/scroll the focused table |
| n | Mark the selected alert normal |
| d | Dismiss the selected alert |
| p | Pause or resume dashboard refresh |
| : or / | Focus the command bar |
| Esc | Leave the command bar |

Commands are entered after `:` or `/`:
`status`, `alerts [n]`, `tag <idle|gaming|compile|browsing|stress>`,
`filter <info|warn|crit|all>`, `normal [id]`, `dismiss [id]`, `pause`,
`resume`, `clear`, `help`, and `quit`. Output appears in the dashboard
console pane.

Dashboard logging:

In dashboard mode, collector output and logs are **not** written to the
console. They are routed to a rotating log file at `Data/db/aurora.log`
(source checkout) or `%LOCALAPPDATA%\Aurora\Data\aurora.log` (packaged app);
the latest WARNING+ messages appear in a strip.

Supported tags are `idle`, `gaming`, `compile`, `browsing`, and `stress`.
`--tag` selects and saves a workload tag in the runtime data directory.
`--plain` selects the headless alert stream; add `--quiet` to suppress
collector sample output. `alerts` prints
recent records from SQLite as severity, timestamp, and title; `status`
prints a labeled system report and database counts, with `N/A` for
unavailable sensors.

For standalone collection or monitoring, run `python -m Data.collector_v2`
or `python -m Data.file_monitor`. Do not run these alongside the CLI `run`
command unless duplicate collection or watcher instances are intended.

To change the tag during a source checkout run, write one supported value to
`Data/workload_tag.txt`. In the packaged app, the runtime data directory is
`%LOCALAPPDATA%\Aurora\Data`.

## File monitoring and alerts

The watcher uses OS filesystem change notifications through watchdog; it does not poll directory contents. Default roots cover Desktop, Documents, Downloads, Music, Pictures, Videos, OneDrive, startup folders, and the temporary folder. The JSON config is [Data/watcher_config.json](Data/watcher_config.json).

By default, cache folders, temporary non-executables, build outputs, `.git` internals, the Aurora checkout and data directory, `.venv`, `site-packages`, `__pycache__`, `Aurora.exe`, and common game-library folders are excluded. Other executables in temporary folders are still observed. Executables and configured critical files are SHA-256 hashed. File edits, executable changes, and startup-path changes are warnings; high-volume ordinary file creation is grouped into an informational event. Event Log clear detections are critical. Event Log subscriptions watch future clear events only; they do not scan historical events.

The shared SQLite `alerts` table stores alert ID, timestamp, module, severity, title, signals JSON, grouped count, dismissed state, and marked-normal feedback. Alerts are retained in SQLite and appear in the live dashboard or are printed by `run --plain`. The packaged app embeds the default watcher config; edit `Data/watcher_config.json` before rebuilding to customize packaged defaults.

## Build the Windows executable

Build on Windows from the repository root. The build script uses `.venv` when
present and otherwise uses the first `python` on `PATH`:

```powershell
.\build_aurora.ps1
```

The one-file console executable is written to `dist\Aurora.exe`. The PyInstaller recipe is [Aurora.spec](Aurora.spec); it collects Textual's hidden imports. Build and runtime data are ignored by Git. The packaged database and workload tag are stored under `%LOCALAPPDATA%\Aurora\Data`, outside PyInstaller's temporary extraction directory. Run elevated only if you need Security/System Event Log clear subscriptions. It does not request elevation or change system settings.

## Tests and evaluation

Install development dependencies and run the unit suite:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

The tests cover the CLI lifecycle, command parsing, Textual `App.run_test()` refresh and key behavior, output routing, exclusions, severity mapping, burst grouping, cooldowns, alert storage/schema, feedback, file hashing, Event Log subscription behavior with mocked Windows APIs, and evaluation scripts.

The scenario runner writes to an isolated temporary watched tree and a fresh SQLite database under `Data/scenario_runs/<run-id>`. It edits a text file, creates a harmless `.exe` data stub that is never executed, copies 100 text files into a test Downloads folder, and simulates Security event 1102 through Module B's queue. It never clears a real Windows Event Log. The default run includes this simulated log-clear case, so explicitly enable it only on a test VM:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_scenarios --i-am-on-a-test-vm
```

To run only non-log scenarios, select them explicitly and omit the test-VM flag:

```powershell
.\.venv\Scripts\python.exe -m scripts.run_scenarios --scenario watched-edit --scenario startup-executable --scenario bulk-copy
```

Score a completed run with its run directory:

```powershell
.\.venv\Scripts\python.exe -m scripts.alert_metrics Data/scenario_runs/<run-id>
```

The metrics output includes precision, recall, F1, and false alarms per hour. By default, false alarms per hour uses the scenario run's elapsed time; `--observation-hours` can provide a longer observation period.

Export collected telemetry for a future workload or anomaly model:

```powershell
.\.venv\Scripts\python.exe -m scripts.export_training_data --output Data/training\telemetry.csv
```

The export contains numeric CPU, memory, disk, network, GPU, rolling, and workload-tag fields from Aurora's SQLite tables. It does not train or activate a model.

Preprocess downloaded SWEAT and CICIDS 2017 archives plus Aurora telemetry:

```powershell
.\.venv\Scripts\python.exe -m scripts.preprocess_datasets
```

The command writes task-specific and combined CSV tables under `Data/datasets/`, plus `preprocessing_manifest.json` with source provenance and row counts. It does not train or activate models.

`aurora_resource_sweat.csv` is the workload-classification input and
`aurora_network_cicids.csv` is the separate network-intrusion input;
`aurora_resource_local.csv` is retained for later Aurora-specific calibration.
Each row retains its source file and sequence position. SWEAT rows also include
a run ID and are split by infrastructure/benchmark/run; CICIDS rows are split
by source file. Both use a deterministic, approximately 80/10/10 split; the
manifest records group and row counts for each split.
Do not train from the combined master CSV: its sources have different feature
schemas and prediction tasks. The local telemetry export is not included in
either external training input. Training and model integration are not
implemented by this preprocessing command.

Measure a running Aurora process against the budget of average CPU below 1% and peak RSS below 150 MB:

```powershell
.\.venv\Scripts\python.exe -m scripts.overhead --pid <Aurora-PID> --minutes 5 --output Data/scenario_runs/overhead.json
```

## Data and configuration

- Source checkout: SQLite telemetry and alerts are in `Data/db/aurora_metrics.db`. Daily telemetry tables are retained for seven days; alert records are kept separately in the same database.
- Packaged app: runtime files are in `%LOCALAPPDATA%\Aurora\Data`.
- `AURORA_MACHINE_ID` sets the Collector v2 machine identifier; the default is `laptop`.
- Runtime output under `Data/db`, `Data/datasets`, `Data/scenario_runs`, and CSV logs is local and ignored by Git.

## Repository map

```text
Core/         Aurora schemas, alerts, and workload interface
Data/         Collector v2, SQLite storage, Module B, watcher configuration
scripts/      Scenario runner, alert metrics, and overhead sampler
tests/        Unit tests (including mocked Windows API tests)
aurora_cli.py CLI entry point for run, alerts, status, and the dashboard
aurora_ui.py  Textual dashboard and pure presentation/command functions
Aurora.spec   PyInstaller one-file console build definition
build_aurora.ps1 Windows build script
```
