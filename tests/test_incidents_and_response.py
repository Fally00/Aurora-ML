"""Phase 4 & 5 tests: incident correlation, safety policies, modes, undo, and engine E2E."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.detect.signals import DetectionSignal
from aurora.engine import DefenseEngine
from aurora.incidents import Incident, IncidentManager, compute_evidence_confidence
from aurora.response.actions import ActionExecutor, QuarantineVault
from aurora.response.audit import AuditLog
from aurora.response.engine import ResponseEngine
from aurora.response.policy import SafetyPolicy
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkTracker
from aurora.telemetry.process_tracker import ProcessRecord, ProcessTracker


class _FakeProcess:
    def __init__(
        self,
        pid: int,
        log: list[tuple[str, int]],
        *,
        name: str = "dropper.exe",
        exe_path: str = "",
        create_time: float = 1000.0,
    ) -> None:
        self.pid = pid
        self.log = log
        self._name = name
        self._exe = exe_path
        self._ct = create_time

    def name(self) -> str:
        return self._name

    def exe(self) -> str:
        return self._exe

    def create_time(self) -> float:
        return self._ct

    def suspend(self) -> None:
        self.log.append(("suspend", self.pid))

    def resume(self) -> None:
        self.log.append(("resume", self.pid))


class TestIncidentCorrelationAndExplainability:
    def test_correlates_four_sources_into_one_explainable_incident(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "inc.db"))
        try:
            mgr = IncidentManager(db)
            exe_path = str(tmp_path / "Temp" / "dropper.exe")

            # Four separate signals across file, process, network, and ML for the same entity
            s_file = DetectionSignal(
                source="file_monitor",
                rule_id="file_executable_change",
                title="Executable created",
                description="dropper.exe created",
                severity="warning",
                confidence=0.62,
                workload="idle",
                file_path=exe_path,
                evidence={"executable": True, "sha256": "abc123"},
            )
            s_proc = DetectionSignal(
                source="process_behavior",
                rule_id="proc_unusual_location",
                title="Executable launched from Temp",
                description="dropper.exe started",
                severity="warning",
                confidence=0.68,
                workload="idle",
                pid=4321,
                process_name="dropper.exe",
                exe_path=exe_path,
                file_path=exe_path,
                evidence={"parent_name": "powershell.exe"},
            )
            s_net = DetectionSignal(
                source="network_behavior",
                rule_id="net_suspicious_process_egress",
                title="Outbound C2 connection",
                description="dropper.exe connected out",
                severity="warning",
                confidence=0.72,
                workload="idle",
                pid=4321,
                process_name="dropper.exe",
                exe_path=exe_path,
                remote_endpoint="198.51.100.99:4444",
            )
            s_ml = DetectionSignal(
                source="ml_anomaly",
                rule_id="ml_isolation_forest_anomaly",
                title="ML anomaly",
                description="abnormal idle spike",
                severity="warning",
                confidence=0.60,
                workload="idle",
                pid=4321,
                process_name="dropper.exe",
                model_version="anomaly_idle:v1",
            )

            mgr.ingest_signals([s_file], evidence_snapshot={"cpu_pct": 12.0}, now_epoch=1000.0)
            mgr.ingest_signals([s_proc, s_net, s_ml], now_epoch=1005.0)

            incidents = mgr.get_incidents()
            assert len(incidents) == 1
            inc = incidents[0]
            assert inc.signal_count == 4
            assert set(inc.sources) == {"file_monitor", "process_behavior", "network_behavior", "ml_anomaly"}
            assert inc.severity == "critical"
            assert inc.confidence >= 0.90
            assert "anomaly_idle:v1" in inc.model_versions
            assert inc.related_files == [exe_path]
            assert inc.related_network == ["198.51.100.99:4444"]
            assert inc.evidence_snapshot["cpu_pct"] == 12.0
            assert "dropper.exe" in inc.explanation
            assert "idle" in inc.explanation
            assert inc.recommended_response["action_type"] == "suspend_process"
        finally:
            db.close_all()

    def test_ml_only_confidence_is_capped_and_never_recommends_remediation(self, tmp_path: Path) -> None:
        sigs = [
            DetectionSignal(
                source="ml_anomaly",
                rule_id="ml_1",
                title="ML spike",
                description="ml",
                severity="warning",
                confidence=0.95,
                workload="idle",
                pid=9999,
                process_name="unknown.exe",
            ),
            DetectionSignal(
                source="baseline_deviation",
                rule_id="base_1",
                title="Baseline spike",
                description="base",
                severity="warning",
                confidence=0.90,
                workload="idle",
                pid=9999,
                process_name="unknown.exe",
            ),
        ]
        assert compute_evidence_confidence(sigs) <= 0.65

        db = MetricsDB(str(tmp_path / "ml_only.db"))
        try:
            mgr = IncidentManager(db)
            incs = mgr.ingest_signals(sigs)
            assert incs[0].has_non_ml_corroboration() is False
            assert incs[0].recommended_response["action_type"] == "none"
        finally:
            db.close_all()


class TestSafetyPoliciesAndAutonomousModes:
    def _build_env(self, tmp_path: Path, *, mode: str = "OBSERVE"):
        db = MetricsDB(str(tmp_path / "resp.db"))
        mgr = IncidentManager(db)
        proc_calls: list[tuple[str, int]] = []
        cmd_calls: list[list[str]] = []

        def fake_cmd(cmd: list[str]) -> tuple[int, str, str]:
            cmd_calls.append(cmd)
            return 0, "Ok.", ""

        proc_registry: dict[int, tuple[str, str]] = {
            7777: ("suspect.exe", str(tmp_path / "Temp" / "suspect.exe")),
            8888: ("evil.exe", str(tmp_path / "Temp" / "evil.exe")),
        }

        def make_fake_proc(pid: int) -> _FakeProcess:
            pname, pexe = proc_registry.get(pid, ("suspect.exe", str(tmp_path / "Temp" / "suspect.exe")))
            return _FakeProcess(pid, proc_calls, name=pname, exe_path=pexe, create_time=1000.0)

        executor = ActionExecutor(
            vault=QuarantineVault(tmp_path / "vault"),
            command_runner=fake_cmd,
            process_factory=make_fake_proc,
            platform_name="nt",
            block_ttl_seconds=60.0,
        )
        policy = SafetyPolicy(
            allowlisted_processes={"trusted_app.exe"},
            allowlisted_paths={str(tmp_path / "allowlisted")},
        )
        audit = AuditLog(tmp_path / "audit.jsonl")
        resp = ResponseEngine(
            storage=db,
            incidents=mgr,
            policy=policy,
            executor=executor,
            audit_log=audit,
            mode=mode,  # type: ignore[arg-type]
            mode_config_path=tmp_path / "mode.json",
            emergency_disable_path=tmp_path / "disabled",
        )
        return db, mgr, resp, proc_calls, cmd_calls

    def test_protected_and_allowlisted_targets_are_always_denied(self, tmp_path: Path) -> None:
        db, mgr, resp, proc_calls, _ = self._build_env(tmp_path, mode="AUTO")
        try:
            for name, pid, exe in [
                ("lsass.exe", 600, r"C:\Windows\System32\lsass.exe"),
                ("MsMpEng.exe", 700, r"C:\ProgramData\Microsoft\Windows Defender\MsMpEng.exe"),
                ("trusted_app.exe", 800, str(tmp_path / "trusted_app.exe")),
                ("python.exe", os.getpid(), str(tmp_path / "python.exe")),
            ]:
                inc = Incident(
                    title="Protected test",
                    severity="critical",
                    confidence=0.95,
                    sources=["process_behavior", "network_behavior"],
                    process_info={"pid": pid, "name": name, "exe_path": exe},
                    recommended_response={
                        "action_type": "suspend_process",
                        "target": {"pid": pid, "name": name, "exe_path": exe},
                        "reason": "test",
                    },
                )
                decision, action = resp.handle_incident(inc)
                assert decision.outcome == "deny"
                assert action is None

            # Protected OS path quarantine refused
            inc_file = Incident(
                title="OS file",
                severity="critical",
                confidence=0.95,
                sources=["file_monitor", "process_behavior"],
                related_files=[r"C:\Windows\System32\drivers\etc\hosts"],
                recommended_response={
                    "action_type": "quarantine_file",
                    "target": {"path": r"C:\Windows\System32\drivers\etc\hosts"},
                    "reason": "test",
                },
            )
            dec, act = resp.handle_incident(inc_file)
            assert dec.outcome == "deny"
            assert act is None

            # Private IP block refused
            inc_ip = Incident(
                title="Local IP",
                severity="critical",
                confidence=0.95,
                sources=["network_behavior", "process_behavior"],
                recommended_response={
                    "action_type": "block_endpoint",
                    "target": {"remote_ip": "192.168.1.1"},
                    "reason": "test",
                },
            )
            dec, act = resp.handle_incident(inc_ip)
            assert dec.outcome == "deny"
            assert act is None
            assert proc_calls == []
        finally:
            db.close_all()

    def test_observe_assist_auto_and_reversible_undo_plus_audit_chain(self, tmp_path: Path) -> None:
        db, mgr, resp, proc_calls, cmd_calls = self._build_env(tmp_path, mode="OBSERVE")
        try:
            # 1. Create a real temporary file for quarantine round-trip test
            suspect_file = tmp_path / "Temp" / "suspect.exe"
            suspect_file.parent.mkdir(parents=True)
            suspect_file.write_bytes(b"HARMLESS_TEST_PAYLOAD")

            s1 = DetectionSignal(
                source="process_behavior",
                rule_id="proc_office_spawn_shell",
                title="Office spawned suspect",
                description="bad ancestry",
                severity="critical",
                confidence=0.84,
                workload="browsing",
                pid=7777,
                process_name="suspect.exe",
                exe_path=str(suspect_file),
                file_path=str(suspect_file),
            )
            s2 = DetectionSignal(
                source="network_behavior",
                rule_id="net_suspicious_process_egress",
                title="C2 egress",
                description="egress",
                severity="warning",
                confidence=0.72,
                workload="browsing",
                pid=7777,
                process_name="suspect.exe",
                remote_endpoint="203.0.113.55:4444",
            )
            inc = mgr.ingest_signals([s1, s2])[0]

            # OBSERVE mode: never acts
            dec_obs, act_obs = resp.handle_incident(inc)
            assert dec_obs.outcome == "abstain"
            assert act_obs is None
            assert proc_calls == []

            # ASSIST mode: queues pending approval, executes only after explicit approve, then undo works!
            resp.set_mode("ASSIST")
            dec_asst, act_asst = resp.handle_incident(inc)
            assert dec_asst.outcome == "require_approval"
            assert act_asst is not None and act_asst.status == "pending"
            assert proc_calls == []

            executed = resp.approve_action(act_asst.action_id)
            assert executed.status == "executed"
            assert proc_calls == [("suspend", 7777)]

            reverted = resp.undo_action(executed.action_id)
            assert reverted.status == "reverted"
            assert proc_calls == [("suspend", 7777), ("resume", 7777)]

            # AUTO mode: file quarantine + restore verifies SHA-256 and restores exact content
            resp.set_mode("AUTO")
            inc_q = Incident(
                title="Quarantine test",
                severity="critical",
                confidence=0.92,
                sources=["file_monitor", "process_behavior"],
                related_files=[str(suspect_file)],
                recommended_response={
                    "action_type": "quarantine_file",
                    "target": {"path": str(suspect_file)},
                    "reason": "corroborated drop",
                },
            )
            mgr._persist(inc_q)
            dec_q, act_q = resp.handle_incident(inc_q)
            assert dec_q.outcome == "execute"
            assert act_q is not None and act_q.status == "executed"
            assert not suspect_file.exists()

            resp.undo_action(act_q.action_id)
            assert suspect_file.exists()
            assert suspect_file.read_bytes() == b"HARMLESS_TEST_PAYLOAD"

            # AUTO mode: temporary firewall block + TTL expiry auto-reverts
            inc_net = Incident(
                title="Block IP test",
                severity="critical",
                confidence=0.91,
                sources=["network_behavior", "process_behavior"],
                related_network=["93.184.216.34:4444"],
                recommended_response={
                    "action_type": "block_endpoint",
                    "target": {"remote_ip": "93.184.216.34", "endpoint": "93.184.216.34:4444"},
                    "reason": "C2 endpoint",
                },
            )
            mgr._persist(inc_net)
            dec_n, act_n = resp.handle_incident(inc_net)
            assert dec_n.outcome == "execute"
            assert act_n is not None and act_n.status == "executed"
            assert any("add" in cmd for cmd in cmd_calls)

            expired = resp.expire_timed_actions(now_epoch=time.time() + 120.0)
            assert expired == 1
            assert any("delete" in cmd for cmd in cmd_calls)

            # Emergency disable forces OBSERVE and blocks re-enabling AUTO until cleared
            resp.emergency_disable()
            assert resp.mode == "OBSERVE"
            assert resp.emergency_disabled is True
            with pytest.raises(RuntimeError):
                resp.set_mode("AUTO")

            # Verify SHA-256 hash chain across entire audit log
            ok, count, msg = resp.audit.verify_chain()
            assert ok is True, msg
            assert count >= 8
        finally:
            db.close_all()

    def test_defense_engine_end_to_end_pipeline(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "e2e.db"))
        try:
            exe_path = tmp_path / "Temp" / "bad.exe"
            exe_path.parent.mkdir()
            exe_path.write_bytes(b"TEST_BINARY")

            proc_batches = [
                [ProcessRecord(pid=10, ppid=4, name="explorer.exe")],
                [
                    ProcessRecord(pid=10, ppid=4, name="explorer.exe"),
                    ProcessRecord(pid=501, ppid=10, name="bad.exe", exe_path=str(exe_path), create_time=200.0),
                ],
            ]
            p_idx = {"n": 0}
            pt = ProcessTracker(process_enumerator=lambda: proc_batches[min(p_idx["n"], len(proc_batches) - 1)])

            conn = ConnectionRecord(
                pid=501,
                process_name="bad.exe",
                protocol="tcp",
                local_addr="10.0.0.2",
                local_port=51234,
                remote_addr="203.0.113.10",
                remote_port=4444,
                status="ESTABLISHED",
                first_seen=0.0,
                last_seen=0.0,
                is_private_remote=False,
                is_loopback=False,
            )
            net_batches = [[], [conn]]
            nt = NetworkTracker(connection_enumerator=lambda: net_batches[min(p_idx["n"], len(net_batches) - 1)])

            engine = DefenseEngine(
                db,
                mode="OBSERVE",
                models_dir=tmp_path / "models",
                profiles_path=tmp_path / "profiles.json",
                quarantine_dir=tmp_path / "vault",
                audit_log_path=tmp_path / "audit.jsonl",
                mode_config_path=tmp_path / "mode.json",
                emergency_disable_path=tmp_path / "disabled",
                process_tracker=pt,
                network_tracker=nt,
                poll_subsystems_every_n_ticks=1,
            )

            # Tick 1: quiet idle baseline
            engine.process_snapshot(SystemSnapshotV2(cpu_pct=4.0, ram_pct=35.0, bandwidth_kbps=10.0))

            # File drop arrives from Module B
            engine.process_alert(
                Alert(
                    module="module_b",
                    severity="warning",
                    title="Executable file changed",
                    signals={"path": str(exe_path), "executable": True},
                )
            )

            # Tick 2: bad.exe launches from Temp and connects to 203.0.113.10:4444
            p_idx["n"] = 1
            incidents = engine.process_snapshot(SystemSnapshotV2(cpu_pct=15.0, ram_pct=38.0, bandwidth_kbps=90.0))
            assert incidents
            inc = engine.incidents.get_incidents()[0]
            assert len(inc.sources) >= 3  # file_monitor + process_behavior + network_behavior (+ temporal sequence!)
            assert inc.severity == "critical"

            state = engine.state_snapshot()
            assert state.mode == "OBSERVE"
            assert state.behavioral_status == "anomalous"
        finally:
            db.close_all()
