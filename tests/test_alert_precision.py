"""False-positive reduction and true-positive precision tests across file, process, network, and storage."""

from __future__ import annotations

from pathlib import Path

from Core.alerts import Alert
from Data.file_monitor import FileChange, FileMonitor, MonitorConfig, is_excluded_path
from Data.storage import MetricsDB
from aurora.detect.network_analyzer import NetworkBehaviorAnalyzer
from aurora.detect.process_analyzer import ProcessBehaviorAnalyzer
from aurora.engine import alert_to_signal
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkEvent
from aurora.telemetry.process_tracker import ProcessRecord


def _monitor_cfg(root: Path, *, threshold: int = 10) -> MonitorConfig:
    return MonitorConfig(
        watch_roots=[str(root)],
        startup_roots=[str(root / "Startup")],
        temp_roots=[str(root / "Temp")],
        critical_paths=[str(root / "hosts")],
        executable_extensions={".exe", ".dll", ".ps1"},
        excluded_directory_names={"cache", ".git", ".vscode"},
        excluded_path_fragments=[],
        burst_window_seconds=0.05,
        burst_threshold=threshold,
        cooldown_seconds=60,
    )


class TestFileMonitorFalsePositiveSuppression:
    def test_transient_atomic_save_and_os_metadata_files_are_ignored(self, tmp_path: Path) -> None:
        cfg = _monitor_cfg(tmp_path)
        noisy_paths = [
            tmp_path / "draft.tmp",
            tmp_path / "~$quarterly_report.docx",
            tmp_path / "installer.crdownload",
            tmp_path / "desktop.ini",
            tmp_path / "Thumbs.db",
            tmp_path / "app.db-wal",
            tmp_path / "editor.swp",
        ]
        for p in noisy_paths:
            assert is_excluded_path(str(p), cfg), f"Expected noisy path excluded: {p}"

        # Real executables and critical paths are NEVER excluded!
        assert not is_excluded_path(str(tmp_path / "Temp" / "dropper.exe"), cfg)
        assert not is_excluded_path(str(tmp_path / "hosts"), cfg)

    def test_ephemeral_create_plus_delete_in_same_batch_produces_zero_alerts(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "ephem.db"))
        try:
            mon = FileMonitor(_monitor_cfg(tmp_path), storage=db, observer_factory=None)
            scratch = str(tmp_path / "atomic_save_1234.txt")
            mon.process_batch([
                FileChange(scratch, "created", 1.0),
                FileChange(scratch, "modified", 1.1),
                FileChange(scratch, "deleted", 1.2),
            ])
            assert db.get_alerts() == []

            # Ephemeral executable create+delete MUST STILL alert (dropper self-delete pattern!)
            dropper = str(tmp_path / "Temp" / "stage1.exe")
            mon.process_batch([
                FileChange(dropper, "created", 2.0),
                FileChange(dropper, "deleted", 2.2),
            ])
            alerts = db.get_alerts()
            assert len(alerts) == 1 and alerts[0].severity == "warning"
        finally:
            db.close_all()

    def test_mass_deletion_burst_groups_into_one_warning_and_escalates(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "burst.db"))
        try:
            mon = FileMonitor(_monitor_cfg(tmp_path, threshold=10), storage=db, observer_factory=None)
            events = [FileChange(str(tmp_path / f"doc_{i}.txt"), "deleted", float(i)) for i in range(15)]
            mon.process_batch(events)

            alerts = db.get_alerts()
            assert len(alerts) == 1
            assert alerts[0].severity == "warning"
            assert alerts[0].grouped_count == 15
            assert alerts[0].signals.get("delete_burst") is True

            # Escalates to DefenseEngine signal (ransomware signal)
            sig = alert_to_signal(alerts[0], workload="idle")
            assert sig is not None and sig.rule_id == "file_mass_deletion_burst"
        finally:
            db.close_all()

    def test_ordinary_single_document_edit_does_not_escalate_to_incident(self) -> None:
        doc_alert = Alert(
            module="module_b",
            severity="warning",
            title="Watched file modified",
            signals={"path": r"C:\Users\Operator\Documents\notes.md", "executable": False, "startup_path": False, "critical_path": False},
        )
        assert alert_to_signal(doc_alert, workload="browsing") is None

    def test_mark_normal_persistently_suppresses_identical_non_critical_repeats(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "normal.db"))
        try:
            mon = FileMonitor(_monitor_cfg(tmp_path), storage=db, observer_factory=None)
            doc = tmp_path / "daily_notes.txt"
            doc.write_text("v1", encoding="utf-8")

            mon.process_batch([FileChange(str(doc), "modified", 1.0)])
            first = db.get_alerts()
            assert len(first) == 1
            assert db.mark_alert_normal(first[0].id) is True

            # Future edits to the exact same operator-approved file stay silent!
            mon.process_batch([FileChange(str(doc), "modified", 120.0)])
            assert len(db.get_alerts(include_dismissed=False)) == 0
            assert len(db.get_alerts(include_dismissed=True)) == 1
        finally:
            db.close_all()


class TestProcessAndNetworkPrecision:
    def test_known_benign_windows_and_ide_cpu_bursts_do_not_false_alert(self) -> None:
        pa = ProcessBehaviorAnalyzer()
        defender = ProcessRecord(
            pid=3100, ppid=500, name="MsMpEng.exe",
            exe_path=r"C:\ProgramData\Microsoft\Windows Defender\MsMpEng.exe",
            cpu_percent=72.0,
        )
        vscode = ProcessRecord(
            pid=4100, ppid=500, name="Code.exe",
            exe_path=r"C:\Users\Operator\AppData\Local\Programs\Microsoft VS Code\Code.exe",
            cpu_percent=65.0,
        )
        sigs = pa.analyze(
            active_processes=[defender, vscode],
            lifecycle_events=[],
            workload="browsing",
            unfamiliar_process_names=["msmpeng.exe", "code.exe"],
        )
        assert sigs == []

        # Genuine unknown temp miner STILL caught!
        miner = ProcessRecord(
            pid=9999, ppid=500, name="cryptox.exe",
            exe_path=r"C:\Users\Operator\AppData\Local\Temp\cryptox.exe",
            cpu_percent=68.0,
        )
        bad_sigs = pa.analyze(active_processes=[miner], lifecycle_events=[], workload="idle")
        assert any(s.rule_id == "proc_unusual_high_cpu" for s in bad_sigs)

    def test_known_https_heartbeat_apps_do_not_trigger_beaconing_but_c2_port_still_does(self) -> None:
        na = NetworkBehaviorAnalyzer(beacon_min_samples=5)
        onedrive = ProcessRecord(
            pid=5001, ppid=100, name="OneDrive.exe",
            exe_path=r"C:\Program Files\Microsoft OneDrive\OneDrive.exe",
        )

        # Regular HTTPS 443 sync heartbeats -> 0 false beacons!
        benign_sigs = []
        for i in range(7):
            c = ConnectionRecord(
                pid=5001, process_name="OneDrive.exe", protocol="tcp",
                local_addr="10.0.0.5", local_port=51000 + i,
                remote_addr="20.190.159.10", remote_port=443,
                status="ESTABLISHED", first_seen=float(i * 30), last_seen=float(i * 30),
                is_private_remote=False, is_loopback=False,
            )
            benign_sigs.extend(na.analyze(
                active_connections=[c],
                network_events=[NetworkEvent("opened", "2026-12-21T12:00:00Z", c)],
                processes_by_pid={5001: onedrive},
                workload="browsing",
                now_monotonic=1000.0 + i * 30.0,
            ))
        assert benign_sigs == []

        # If OneDrive ever hits high-risk C2 port 4444 -> STILL caught immediately!
        evil_c = ConnectionRecord(
            pid=5001, process_name="OneDrive.exe", protocol="tcp",
            local_addr="10.0.0.5", local_port=52000,
            remote_addr="93.184.216.34", remote_port=4444,
            status="ESTABLISHED", first_seen=2000.0, last_seen=2000.0,
            is_private_remote=False, is_loopback=False,
        )
        evil_sigs = na.analyze(
            active_connections=[evil_c],
            network_events=[NetworkEvent("opened", "2026-12-21T12:05:00Z", evil_c)],
            processes_by_pid={5001: onedrive},
            workload="browsing",
            now_monotonic=2000.0,
        )
        assert any(s.rule_id == "net_suspicious_remote_port" for s in evil_sigs)

    def test_unattributed_pid_zero_or_unknown_sockets_never_trigger_false_fanout(self) -> None:
        na = NetworkBehaviorAnalyzer(fanout_threshold=5)
        sigs = []
        for i in range(10):
            c = ConnectionRecord(
                pid=0, process_name="unknown", protocol="tcp",
                local_addr="10.0.0.5", local_port=55000 + i,
                remote_addr=f"93.184.216.{10 + i}", remote_port=443,
                status="TIME_WAIT", first_seen=float(i), last_seen=float(i),
                is_private_remote=False, is_loopback=False,
            )
            sigs.extend(na.analyze(
                active_connections=[c],
                network_events=[NetworkEvent("opened", "2026-12-21T12:00:00Z", c)],
                processes_by_pid={},
                workload="browsing",
                now_monotonic=100.0 + i,
            ))
        assert sigs == []

    def test_statistical_only_browsing_drift_does_not_create_fake_incidents_or_blame_aurora(
        self, tmp_path: Path
    ) -> None:
        from Core.schema_v2 import SystemSnapshotV2
        from aurora.engine import DefenseEngine
        from aurora.telemetry.process_tracker import ProcessRecord, ProcessTracker
        from aurora.telemetry.network_tracker import NetworkTracker

        db = MetricsDB(str(tmp_path / "stat_only.db"))
        try:
            aurora_gui = ProcessRecord(
                pid=18692, ppid=100, name="AuroraGUI.exe",
                exe_path=r"C:\Users\Operator\AppData\Local\Programs\Aurora\AuroraGUI.exe",
                cpu_percent=12.0,
            )
            pt = ProcessTracker(process_enumerator=lambda: [aurora_gui])
            nt = NetworkTracker(connection_enumerator=lambda: [])
            engine = DefenseEngine(
                db,
                models_dir=str(tmp_path / "models"),
                profiles_path=str(tmp_path / "profiles.json"),
                process_tracker=pt,
                network_tracker=nt,
            )
            # Train browsing baseline with low RAM & bandwidth
            for _ in range(35):
                engine.profiles.update(
                    "browsing",
                    {"cpu_pct": 12.0, "ram_pct": 55.0, "disk_pct": 45.0, "bandwidth_kbps": 500.0},
                    confidence=0.95,
                    trusted=True,
                )
            # Now simulate normal browsing spike (RAM 72%, bandwidth 14 Mbps) with AuroraGUI running
            snap = SystemSnapshotV2(
                cpu_pct=18.0, ram_pct=72.0, disk_pct=45.0, bandwidth_kbps=14000.0, workload_tag="browsing"
            )
            created = engine.process_snapshot(snap)
            assert created == []
            assert engine.incidents.get_incidents(include_closed=False) == []
        finally:
            db.close_all()
