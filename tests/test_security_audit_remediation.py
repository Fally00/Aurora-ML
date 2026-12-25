"""Adversarial security & reliability regression tests for Findings 01-09."""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.detect.signals import DetectionSignal
from aurora.engine import DefenseEngine
from aurora.incidents import IncidentManager
from aurora.response.actions import ActionExecutor, ActionRecord, QuarantineVault
from aurora.response.audit import AuditLog
from aurora.response.engine import ResponseEngine
from aurora.response.policy import SafetyPolicy
from aurora.telemetry.process_tracker import _sanitize_cmdline
from aurora.workload.profiles import WorkloadProfileStore


class _FakeProc:
    def __init__(self, pid: int, name: str, exe_path: str, create_time: float) -> None:
        self._pid = pid
        self._name = name
        self._exe = exe_path
        self._ct = create_time
        self.suspended = False
        self.resumed = False

    def name(self) -> str:
        return self._name

    def exe(self) -> str:
        return self._exe

    def create_time(self) -> float:
        return self._ct

    def suspend(self) -> None:
        self.suspended = True

    def resume(self) -> None:
        self.resumed = True


def _make_response_engine(tmp_path: Path, *, process_factory=None) -> tuple[MetricsDB, IncidentManager, ResponseEngine]:
    db = MetricsDB(str(tmp_path / "sec_audit.db"))
    mgr = IncidentManager(db)
    policy = SafetyPolicy()
    vault = QuarantineVault(tmp_path / "vault", policy=policy)
    executor = ActionExecutor(
        vault=vault,
        policy=policy,
        process_factory=process_factory or (lambda pid: _FakeProc(pid, "evil.exe", str(tmp_path / "evil.exe"), 1000.0)),
    )
    resp = ResponseEngine(
        storage=db,
        incidents=mgr,
        policy=policy,
        executor=executor,
        audit_log=AuditLog(tmp_path / "audit.jsonl"),
        mode="ASSIST",
        mode_config_path=tmp_path / "mode.json",
        emergency_disable_path=tmp_path / "emergency_disabled",
    )
    return db, mgr, resp


class TestFinding01EmergencyDisableEnforcement:
    def test_approve_action_cannot_bypass_emergency_disable(self, tmp_path: Path) -> None:
        db, _mgr, resp = _make_response_engine(tmp_path)
        try:
            target_file = tmp_path / "Temp" / "dropper.exe"
            target_file.parent.mkdir()
            target_file.write_bytes(b"PAYLOAD")

            _dec, rec = resp.propose_action(
                incident_id="inc-emg-1",
                action_type="quarantine_file",
                target={"path": str(target_file)},
                justification="corroborated dropper",
            )
            assert rec is not None and rec.status == "pending"

            # Engage panic via external marker file (simulating concurrent panic toggle)
            resp._emergency_file.write_text("EMERGENCY_DISABLED\n", encoding="utf-8")
            with pytest.raises(PermissionError, match="Emergency autonomous disable"):
                resp.approve_action(rec.action_id, actor="operator")
            assert target_file.exists(), "File must NOT be moved when emergency disable is active"
        finally:
            db.close_all()

    def test_emergency_disable_cancels_all_pending_actions_beyond_200(self, tmp_path: Path) -> None:
        db, _mgr, resp = _make_response_engine(tmp_path)
        try:
            for i in range(215):
                rec = ActionRecord(
                    incident_id=f"inc-bulk-{i}",
                    action_type="quarantine_file",
                    target={"path": str(tmp_path / f"f_{i}.exe")},
                    justification="test",
                    mode="ASSIST",
                    status="pending",
                )
                resp._save_action(rec)

            cancelled = resp.emergency_disable(actor="operator")
            assert cancelled == 215
            assert resp._list_actions_by_status("pending") == []
        finally:
            db.close_all()


class TestFinding02SymlinkAndDynamicProtectedPaths:
    def test_dynamic_windows_env_roots_are_protected(self) -> None:
        with patch.dict(
            os.environ,
            {"SystemRoot": r"D:\CustomWindows", "ProgramFiles": r"E:\CustomPrograms"},
            clear=False,
        ):
            pol = SafetyPolicy()
            prot_win, _ = pol.is_protected_path(r"D:\CustomWindows\System32\kernel32.dll")
            prot_pf, _ = pol.is_protected_path(r"E:\CustomPrograms\App\app.exe")
            assert prot_win is True
            assert prot_pf is True

    def test_symlink_target_is_rejected_by_policy_and_quarantine_vault(self, tmp_path: Path) -> None:
        real_file = tmp_path / "real_target.exe"
        real_file.write_bytes(b"SENSITIVE_TARGET")
        link_path = tmp_path / "Downloads" / "symlink_bait.exe"
        link_path.parent.mkdir()
        try:
            os.symlink(real_file, link_path)
        except (OSError, NotImplementedError):
            pytest.skip("OS environment does not permit unprivileged symlink creation")

        pol = SafetyPolicy()
        prot, reason = pol.is_protected_path(str(link_path))
        assert prot is True and "symlink" in reason.lower()

        vault = QuarantineVault(tmp_path / "vault", policy=pol)
        with pytest.raises(PermissionError, match="symlink|reparse|protected"):
            vault.quarantine(link_path, action_id="act-sym-1", evidence={})
        assert real_file.exists(), "Underlying symlink target must NEVER be touched"

    def test_windows_reparse_point_junction_rejected_even_without_symlink_privs(self, tmp_path: Path) -> None:
        fake_junc = tmp_path / "Downloads" / "junction_file.exe"
        fake_junc.parent.mkdir()
        fake_junc.write_bytes(b"BAIT")

        class _FakeReparseStat:
            st_mode = 0o100644
            st_file_attributes = 0x0400  # FILE_ATTRIBUTE_REPARSE_POINT

        pol = SafetyPolicy()
        with patch("aurora.response.policy.os.lstat", return_value=_FakeReparseStat()):
            prot, reason = pol.is_protected_path(str(fake_junc))
            assert prot is True and "reparse" in reason.lower()

            vault = QuarantineVault(tmp_path / "vault", policy=pol)
            with pytest.raises(PermissionError, match="reparse|symlink"):
                vault.quarantine(fake_junc, action_id="act-junc-1", evidence={})
        assert fake_junc.exists()


class TestFinding03ProcessIdentityVerification:
    def test_pid_reuse_aborts_suspend_and_resume(self, tmp_path: Path) -> None:
        live_proc = _FakeProc(pid=4242, name="notepad.exe", exe_path=str(tmp_path / "notepad.exe"), create_time=2000.0)
        vault = QuarantineVault(tmp_path / "vault")
        executor = ActionExecutor(vault=vault, process_factory=lambda _pid: live_proc)

        # Case A: PID reused (different create_time / name) BEFORE suspend -> MUST ABORT!
        rec_stale = ActionRecord(
            incident_id="inc-pid-reuse",
            action_type="suspend_process",
            target={
                "pid": 4242,
                "name": "evil_dropper.exe",
                "exe_path": str(tmp_path / "Temp" / "evil_dropper.exe"),
                "create_time": 1000.0,
            },
            justification="suspicious",
            mode="ASSIST",
        )
        with pytest.raises(RuntimeError, match="Process identity mismatch"):
            executor.execute(rec_stale)
        assert live_proc.suspended is False

        # Case B: PID reused by protected OS process (lsass.exe) -> MUST REFUSE!
        lsass_proc = _FakeProc(pid=4242, name="lsass.exe", exe_path=r"C:\Windows\System32\lsass.exe", create_time=1000.0)
        exec_lsass = ActionExecutor(vault=vault, process_factory=lambda _pid: lsass_proc)
        with pytest.raises(PermissionError, match="protected process"):
            exec_lsass.execute(rec_stale)
        assert lsass_proc.suspended is False

        # Case C: Suspend valid matching process, then PID gets reused before undo -> resume MUST ABORT!
        evil_proc = _FakeProc(
            pid=5151,
            name="evil_dropper.exe",
            exe_path=str(tmp_path / "Temp" / "evil_dropper.exe"),
            create_time=1500.0,
        )
        current = {"proc": evil_proc}
        exec_dyn = ActionExecutor(vault=vault, process_factory=lambda _pid: current["proc"])
        rec_ok = ActionRecord(
            incident_id="inc-pid-ok",
            action_type="suspend_process",
            target={
                "pid": 5151,
                "name": "evil_dropper.exe",
                "exe_path": str(tmp_path / "Temp" / "evil_dropper.exe"),
                "create_time": 1500.0,
            },
            justification="suspicious",
            mode="ASSIST",
        )
        exec_dyn.execute(rec_ok)
        assert evil_proc.suspended is True

        # Swap PID 5151 to a newly spawned benign process before undo
        reused = _FakeProc(pid=5151, name="chrome.exe", exe_path=str(tmp_path / "chrome.exe"), create_time=1900.0)
        current["proc"] = reused
        with pytest.raises(RuntimeError, match="Process identity mismatch"):
            exec_dyn.undo(rec_ok)
        assert reused.resumed is False


class TestFinding04ApprovalValidatesExactActionRecordTarget:
    def test_approve_action_validates_action_record_target_not_incident_target(self, tmp_path: Path) -> None:
        db, mgr, resp = _make_response_engine(tmp_path)
        try:
            # Create a benign-looking incident recommending quarantine of a safe Temp path
            safe_file = tmp_path / "Temp" / "harmless.exe"
            safe_file.parent.mkdir()
            safe_file.write_bytes(b"DATA")
            inc = mgr.ingest_signals([
                DetectionSignal(
                    source="file_monitor",
                    rule_id="file_executable_change",
                    title="Dropper detected",
                    description="dropped",
                    severity="warning",
                    confidence=0.80,
                    workload="idle",
                    file_path=str(safe_file),
                    evidence={"executable": True},
                )
            ])[0]

            # Pending ActionRecord points to a PROTECTED Windows OS file instead of incident's file!
            tampered_rec = ActionRecord(
                incident_id=inc.id,
                action_type="quarantine_file",
                target={"path": r"C:\Windows\System32\cmd.exe"},
                justification="mismatched target",
                mode="ASSIST",
                status="pending",
            )
            resp._save_action(tampered_rec)

            with pytest.raises(PermissionError, match="Refused|protected"):
                resp.approve_action(tampered_rec.action_id, actor="operator")
            saved = resp.get_action(tampered_rec.action_id)
            assert saved is not None and saved.status == "denied"

            # Standalone ActionRecord with NO incident_id row pointing to protected path -> ALSO DENIED!
            orphan_rec = ActionRecord(
                incident_id="nonexistent-incident-id",
                action_type="quarantine_file",
                target={"path": r"C:\Windows\System32\notepad.exe"},
                justification="orphan protected target",
                mode="ASSIST",
                status="pending",
            )
            resp._save_action(orphan_rec)
            with pytest.raises(PermissionError, match="Refused|protected"):
                resp.approve_action(orphan_rec.action_id, actor="operator")
        finally:
            db.close_all()


class TestFindings05And06EngineLifecycleAndPriorityQueues:
    def test_stop_raises_timeout_and_prevents_duplicate_worker_when_stuck(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "stuck.db"))
        release = threading.Event()
        entered = threading.Event()
        engine = DefenseEngine(
            db,
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
        )
        try:
            def slow_snap(_snap):
                entered.set()
                release.wait(timeout=3.0)
                return []

            engine.process_snapshot = slow_snap  # type: ignore[method-assign]
            engine.start()
            original_worker = engine._worker
            engine.submit_snapshot(SystemSnapshotV2(cpu_pct=10.0, ram_pct=40.0, disk_pct=50.0))
            assert entered.wait(timeout=2.0)

            with pytest.raises(TimeoutError, match="failed to stop"):
                engine.stop(timeout=0.05)

            # Worker reference must remain intact so start() CANNOT spawn a duplicate worker!
            assert engine.is_active is True
            engine.start()
            assert engine._worker is original_worker
        finally:
            release.set()
            engine.stop(timeout=3.0)
            db.close_all()

    def test_priority_alert_queue_survives_snapshot_flood_and_drains_first(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "prio.db"))
        engine = DefenseEngine(
            db,
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
            queue_maxsize=16,
        )
        try:
            # Flood the Priority 2 snapshot queue to overflow
            for i in range(25):
                engine.submit_snapshot(SystemSnapshotV2(cpu_pct=float(i), ram_pct=40.0, disk_pct=50.0))
            assert engine.dropped_snapshot_events == 9
            assert engine.dropped_security_events == 0

            # Priority 1 security alert MUST still enqueue with zero security drops!
            sec_alert = Alert(
                module="module_b",
                severity="critical",
                title="Startup executable created",
                signals={"path": str(tmp_path / "Startup" / "evil.exe"), "executable": True, "startup_path": True},
            )
            assert engine.submit_alert(sec_alert) is True
            assert engine.dropped_security_events == 0

            # Dequeue MUST return Priority 1 security alert BEFORE any queued snapshot!
            first = engine._dequeue_next(timeout=0.1)
            assert first is not None and first[0] == "alert"
        finally:
            db.close_all()


class TestFinding07And09CmdlineRedactionAndBaselineTrust:
    def test_cmdline_redacts_secrets_tokens_and_url_credentials(self) -> None:
        cmd1 = ["python.exe", "deploy.py", "--env", "prod", "--api-key", "SUPER_SECRET_999", "--password=MyPass!123"]
        s1 = _sanitize_cmdline(cmd1)
        assert "SUPER_SECRET_999" not in s1
        assert "MyPass!123" not in s1
        assert "[REDACTED]" in s1
        assert "deploy.py" in s1 and "--env prod" in s1

        cmd2 = "curl -H 'Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.secretpayload' https://admin:hunter2@api.example.com/v1"
        s2 = _sanitize_cmdline(cmd2, max_len=240)
        assert "eyJhbGciOiJIUzI1NiJ9" not in s2
        assert "hunter2" not in s2
        assert "[REDACTED]" in s2

    def test_probationary_baseline_rejects_unflagged_spikes_and_supports_rollback(self, tmp_path: Path) -> None:
        store = WorkloadProfileStore(tmp_path / "profiles.json", maturity_samples=30)
        # Train mature idle baseline at ~5% CPU
        for _ in range(35):
            assert store.update("idle", {"cpu_pct": 5.0, "ram_pct": 40.0}, confidence=0.95, trusted=True)

        assert store.update("unknown", {"cpu_pct": 99.0}, confidence=1.0, trusted=True) is False
        store.snapshot_trusted("idle")

        # Sudden unflagged 95% CPU spike during idle -> rejected by probationary guard!
        accepted = store.update("idle", {"cpu_pct": 95.0, "ram_pct": 40.0}, confidence=0.95, trusted=True)
        assert accepted is False
        assert store.probationary_rejections >= 1

        # Simulate gradual drift then roll back cleanly to trusted snapshot
        orig_mean = store.get_profile("idle").metrics["cpu_pct"].ewma_mean
        for _ in range(15):
            store.update("idle", {"cpu_pct": 18.0, "ram_pct": 40.0}, confidence=0.95, trusted=True)
        assert store.get_profile("idle").metrics["cpu_pct"].ewma_mean > orig_mean
        assert store.rollback_to_snapshot("idle") is True
        assert abs(store.get_profile("idle").metrics["cpu_pct"].ewma_mean - orig_mean) < 0.01


class TestSecondReviewUndoSerializationAndRetention:
    def test_emergency_revert_resumes_processes_but_keeps_quarantined_files_vaulted(self, tmp_path: Path) -> None:
        proc = _FakeProc(pid=8080, name="evil.exe", exe_path=str(tmp_path / "Temp" / "evil.exe"), create_time=1234.0)
        db, _mgr, resp = _make_response_engine(tmp_path, process_factory=lambda _pid: proc)
        try:
            # 1. Suspend process via ASSIST -> approve
            _, rec_proc = resp.propose_action(
                incident_id="inc-rev-1",
                action_type="suspend_process",
                target={"pid": 8080, "name": "evil.exe", "exe_path": str(tmp_path / "Temp" / "evil.exe"), "create_time": 1234.0},
                justification="suspend test",
            )
            assert rec_proc is not None
            resp.approve_action(rec_proc.action_id)
            assert proc.suspended is True

            # 2. Quarantine malicious file via ASSIST -> approve
            mal_file = tmp_path / "Temp" / "payload.exe"
            mal_file.parent.mkdir(exist_ok=True)
            mal_file.write_bytes(b"SUSPICIOUS_BYTES")
            _, rec_file = resp.propose_action(
                incident_id="inc-rev-2",
                action_type="quarantine_file",
                target={"path": str(mal_file)},
                justification="quarantine test",
            )
            assert rec_file is not None
            resp.approve_action(rec_file.action_id)
            assert not mal_file.exists()

            # 3. Emergency disable with revert_active=True MUST resume process,
            #    but MUST keep quarantined file safely in the vault (not re-exposed)!
            resp.emergency_disable(actor="operator", revert_active=True)
            assert proc.resumed is True
            assert not mal_file.exists(), "Quarantined file must NOT be auto-restored on panic"
            assert resp.get_action(rec_proc.action_id).status == "reverted"  # type: ignore[union-attr]
            assert resp.get_action(rec_file.action_id).status == "executed"  # type: ignore[union-attr]
        finally:
            db.close_all()

    def test_concurrent_undo_is_serialized_and_never_double_resumes(self, tmp_path: Path) -> None:
        resume_calls = {"n": 0}

        class _SlowResumeProc(_FakeProc):
            def resume(self) -> None:
                time.sleep(0.05)
                resume_calls["n"] += 1
                self.resumed = True

        proc = _SlowResumeProc(pid=9090, name="evil.exe", exe_path=str(tmp_path / "evil.exe"), create_time=2222.0)
        db, _mgr, resp = _make_response_engine(tmp_path, process_factory=lambda _pid: proc)
        try:
            _, rec = resp.propose_action(
                incident_id="inc-conc-undo",
                action_type="suspend_process",
                target={"pid": 9090, "name": "evil.exe", "exe_path": str(tmp_path / "evil.exe"), "create_time": 2222.0},
                justification="test",
            )
            assert rec is not None
            resp.approve_action(rec.action_id)

            outcomes: list[str] = []

            def worker() -> None:
                try:
                    resp.undo_action(rec.action_id, actor="operator")
                    outcomes.append("ok")
                except ValueError:
                    outcomes.append("already_reverted")

            t1 = threading.Thread(target=worker)
            t2 = threading.Thread(target=worker)
            t1.start()
            t2.start()
            t1.join(timeout=3.0)
            t2.join(timeout=3.0)

            assert sorted(outcomes) == ["already_reverted", "ok"]
            assert resume_calls["n"] == 1
        finally:
            db.close_all()

    def test_prune_old_data_scrubs_expired_incident_cmdline_summaries(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "retention.db"))
        try:
            mgr = IncidentManager(db)
            inc = mgr.ingest_signals([
                DetectionSignal(
                    source="process_behavior",
                    rule_id="proc_unusual_location",
                    title="Temp executable started",
                    description="started",
                    severity="warning",
                    confidence=0.70,
                    workload="idle",
                    pid=7777,
                    process_name="tool.exe",
                    exe_path=str(tmp_path / "Temp" / "tool.exe"),
                    evidence={"cmdline_summary": "tool.exe --custom-opaque-arg xyz123"},
                )
            ])[0]
            # Backdate incident updated_at beyond 24h retention
            db.connection().execute(
                "UPDATE incidents SET updated_at = '2025-01-01T00:00:00+00:00' WHERE id = ?",
                (inc.id,),
            )
            db.connection().commit()

            db.prune_old_data(cmdline_retention_hours=24.0)
            reloaded = mgr.get_incident(inc.id)
            assert reloaded is not None
            assert reloaded.process_info.get("cmdline_summary") == "[EXPIRED]"
            # Forensic non-sensitive metadata preserved
            assert reloaded.process_info.get("name") == "tool.exe"
        finally:
            db.close_all()


class TestRoundTwoFindingsAThroughG:
    def test_finding_a_restore_treats_metadata_as_untrusted(self, tmp_path: Path) -> None:
        import json as _json

        src = tmp_path / "Temp" / "sample.exe"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(b"BENIGN_BYTES")

        vault = QuarantineVault(tmp_path / "vault")
        vault.quarantine(src, action_id="act_safe_01", evidence={})
        meta_path = tmp_path / "vault" / "act_safe_01" / "metadata.json"
        orig_meta = _json.loads(meta_path.read_text(encoding="utf-8"))

        # 1. Path traversal action_id rejected
        with pytest.raises(ValueError, match="Unsafe quarantine action_id"):
            vault.restore("../act_safe_01")

        # 2. Tampered vault_path pointing outside the vault (even if re-signed with HMAC!) -> rejected!
        from aurora.response.actions import _metadata_hmac

        key = vault._get_or_create_key()
        outside = tmp_path / "outside.bin"
        outside.write_bytes(b"BENIGN_BYTES")
        bad_vp = dict(orig_meta, vault_path=str(outside))
        bad_vp["meta_hmac"] = _metadata_hmac(key, bad_vp)
        meta_path.write_text(_json.dumps(bad_vp), encoding="utf-8")
        with pytest.raises(PermissionError, match="outside quarantine vault"):
            vault.restore("act_safe_01")

        # 3. Tampered original_path pointing into C:\Windows\System32 (even if re-signed) -> rejected!
        bad_orig = dict(orig_meta, original_path=r"C:\Windows\System32\hijack.exe")
        bad_orig["meta_hmac"] = _metadata_hmac(key, bad_orig)
        meta_path.write_text(_json.dumps(bad_orig), encoding="utf-8")
        with pytest.raises(PermissionError, match="protected path"):
            vault.restore("act_safe_01")

        # 4. Restore valid metadata -> succeeds cleanly
        meta_path.write_text(_json.dumps(orig_meta), encoding="utf-8")
        restored = vault.restore("act_safe_01")
        assert Path(restored).exists()

    def test_finding_b_process_identity_fails_closed_on_access_denied(self, tmp_path: Path) -> None:
        import psutil as _psutil

        class _DeniedProc(_FakeProc):
            def create_time(self) -> float:
                raise _psutil.AccessDenied(pid=self._pid)

        denied = _DeniedProc(pid=3333, name="evil.exe", exe_path=str(tmp_path / "evil.exe"), create_time=1000.0)
        executor = ActionExecutor(vault=QuarantineVault(tmp_path / "vault"), process_factory=lambda _pid: denied)
        rec = ActionRecord(
            incident_id="inc-denied",
            action_type="suspend_process",
            target={"pid": 3333, "name": "evil.exe", "exe_path": str(tmp_path / "evil.exe"), "create_time": 1000.0},
            justification="test",
            mode="ASSIST",
        )
        with pytest.raises(RuntimeError, match="fail-closed"):
            executor.execute(rec)
        assert denied.suspended is False

    def test_finding_c_emergency_disable_surfaces_persistence_failure(self, tmp_path: Path) -> None:
        db, _mgr, resp = _make_response_engine(tmp_path)
        try:
            # Make emergency marker path a directory so atomic write fails with OSError
            resp._emergency_file.mkdir(parents=True, exist_ok=True)
            with patch("aurora.response.engine.os.replace", side_effect=OSError("disk read-only")):
                with pytest.raises(RuntimeError, match="durable panic marker could not be persisted"):
                    resp.emergency_disable(actor="operator")
            # In-memory emergency state MUST still be engaged!
            assert resp.emergency_disabled is True
            assert resp.mode == "OBSERVE"
        finally:
            db.close_all()

    def test_finding_d_alert_spillover_and_anti_starvation_fair_scheduling(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "spill.db"))
        engine = DefenseEngine(
            db,
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
            queue_maxsize=16,  # alert queue maxsize = 64
        )
        try:
            # Submit 70 alerts (> 64 RAM queue) -> overflow spills durably to SQLite, 0 dropped!
            for i in range(70):
                ok = engine.submit_alert(
                    Alert(module="module_b", severity="warning", title=f"Alert {i}")
                )
                assert ok is True
            assert engine.spilled_security_events == 6
            assert engine.dropped_security_events == 0

            # Enqueue a snapshot too and verify anti-starvation yields 1 snapshot after max_alert_burst!
            engine.submit_snapshot(SystemSnapshotV2(cpu_pct=15.0, ram_pct=45.0, disk_pct=50.0))
            kinds = [engine._dequeue_next(timeout=0.05)[0] for _ in range(10)]  # type: ignore[index]
            assert "snapshot" in kinds, f"Snapshots starved during alert flood: {kinds}"
            assert kinds[:8] == ["alert"] * 8 and kinds[8] == "snapshot"
        finally:
            db.close_all()

    def test_finding_e_persistent_trusted_snapshots_and_long_term_drift(self, tmp_path: Path) -> None:
        prof_file = tmp_path / "profiles.json"
        store1 = WorkloadProfileStore(prof_file, maturity_samples=30)
        for _ in range(35):
            store1.update("idle", {"cpu_pct": 5.0, "ram_pct": 40.0}, confidence=0.95, trusted=True)
        store1.snapshot_trusted("idle")

        # Simulate gradual slow creep below single-tick z=4.0 threshold
        for step in range(40):
            store1.update("idle", {"cpu_pct": 18.0 + step * 0.25, "ram_pct": 40.0}, confidence=0.95, trusted=True)
        store1.save()

        # Reload in a brand-new WorkloadProfileStore (simulating Aurora restart)
        store2 = WorkloadProfileStore(prof_file, maturity_samples=30)
        drift = store2.detect_long_term_drift("idle", max_drift_z=1.5)
        assert drift["drifted"] is True
        assert drift["retained_snapshots"] >= 1

        # Durable rollback restores original ~5% baseline even after restart!
        assert store2.rollback_to_snapshot("idle", index=0) is True
        assert store2.get_profile("idle").metrics["cpu_pct"].ewma_mean < 7.0

    def test_finding_f_post_move_hash_detects_in_place_modification_race(self, tmp_path: Path) -> None:
        src = tmp_path / "Temp" / "racy.exe"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(b"ORIGINAL_BYTES")

        vault = QuarantineVault(tmp_path / "vault")
        import shutil as _shutil

        real_move = _shutil.move

        def mutating_move(a: str, b: str) -> str:
            res = real_move(a, b)
            # Simulate attacker mutating content right as file moved
            Path(b).write_bytes(b"TAMPERED_BYTES")
            return res

        with patch("aurora.response.actions.shutil.move", side_effect=mutating_move):
            with pytest.raises(RuntimeError, match="modified in-place during quarantine move"):
                vault.quarantine(src, action_id="act_race_01", evidence={})

    def test_finding_g_assistant_proposal_never_counts_as_telemetry_corroboration(self, tmp_path: Path) -> None:
        from aurora.incidents import Incident

        pol = SafetyPolicy()
        inc = Incident(
            title="Assistant proposed quarantine",
            severity="warning",
            confidence=0.95,
            sources=["assistant_proposal", "operator_manual"],
            recommended_response={
                "action_type": "quarantine_file",
                "target": {"path": str(tmp_path / "Temp" / "uncorroborated.exe")},
            },
        )
        # Never counts as telemetry corroboration and NEVER executes in AUTO!
        assert inc.has_non_ml_corroboration() is False
        dec_auto = pol.evaluate(inc, mode="AUTO", manual_proposal=True)
        assert dec_auto.outcome == "abstain"

        # Permitted ONLY in ASSIST where explicit human operator approval is mandatory!
        dec_assist = pol.evaluate(inc, mode="ASSIST", manual_proposal=True, explicit_approval=False)
        assert dec_assist.outcome == "require_approval"
        assert "manual_proposal_requires_human_approval" in dec_assist.checks_passed


class TestRoundThreeFindings1Through4:
    def test_finding_1_restore_blocks_unauthenticated_redirect_and_target_mismatch(self, tmp_path: Path) -> None:
        import json as _json
        from aurora.response.actions import _metadata_hmac

        src = tmp_path / "Temp" / "orig_dropper.exe"
        src.parent.mkdir(exist_ok=True)
        src.write_bytes(b"SAMPLE_PAYLOAD")
        redirect_dest = tmp_path / "OtherUnprotectedDir" / "redirected.exe"
        redirect_dest.parent.mkdir(exist_ok=True)

        vault = QuarantineVault(tmp_path / "vault")
        vault.quarantine(src, action_id="act_redir_01", evidence={})
        meta_path = tmp_path / "vault" / "act_redir_01" / "metadata.json"
        orig_meta = _json.loads(meta_path.read_text(encoding="utf-8"))

        # A. Editing original_path to another UNPROTECTED path without HMAC -> rejected!
        edited = dict(orig_meta, original_path=str(redirect_dest))
        meta_path.write_text(_json.dumps(edited), encoding="utf-8")
        with pytest.raises(PermissionError, match="HMAC authentication failed"):
            vault.restore("act_redir_01")
        assert not redirect_dest.exists()

        # B. Even if attacker re-signs metadata with vault key, ActionRecord expected_original_path catches redirect!
        key = vault._get_or_create_key()
        edited["meta_hmac"] = _metadata_hmac(key, edited)
        meta_path.write_text(_json.dumps(edited), encoding="utf-8")
        with pytest.raises(PermissionError, match="authoritative ActionRecord target"):
            vault.restore("act_redir_01", expected_original_path=src)
        assert not redirect_dest.exists()

        # C. Restore valid metadata with matching ActionRecord target -> succeeds!
        meta_path.write_text(_json.dumps(orig_meta), encoding="utf-8")
        restored = vault.restore("act_redir_01", expected_original_path=src)
        assert Path(restored).exists()

    def test_finding_2_emergency_disable_and_reset_are_mutually_serialized(self, tmp_path: Path) -> None:
        db, _mgr, resp = _make_response_engine(tmp_path)
        try:
            # Queue pending actions so emergency_disable spends measurable time inside _exec_lock
            for i in range(15):
                resp._save_action(
                    ActionRecord(
                        incident_id=f"inc-race-{i}",
                        action_type="quarantine_file",
                        target={"path": str(tmp_path / f"r_{i}.exe")},
                        justification="race test",
                        mode="ASSIST",
                        status="pending",
                    )
                )

            order: list[str] = []
            entered_panic = threading.Event()
            orig_save = resp._save_action

            def slow_save(rec: ActionRecord) -> None:
                if rec.status == "cancelled" and not entered_panic.is_set():
                    entered_panic.set()
                    time.sleep(0.08)
                orig_save(rec)

            resp._save_action = slow_save  # type: ignore[method-assign]

            def do_panic() -> None:
                resp.emergency_disable(actor="operator")
                order.append("panic_done")

            def do_reset() -> None:
                assert entered_panic.wait(timeout=2.0)
                resp.reset_emergency_disable(actor="operator")
                order.append("reset_done")

            t1 = threading.Thread(target=do_panic)
            t2 = threading.Thread(target=do_reset)
            t1.start()
            t2.start()
            t1.join(timeout=4.0)
            t2.join(timeout=4.0)

            # Reset MUST wait until emergency_disable completes (serialized by _exec_lock)
            assert order == ["panic_done", "reset_done"]
            assert resp._list_actions_by_status("pending") == []
            assert resp.emergency_disabled is False
            assert resp.mode == "OBSERVE"
        finally:
            db.close_all()

    def test_finding_3_spilled_alerts_are_not_starved_under_sustained_ram_alerts(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "spill_fair.db"))
        engine = DefenseEngine(
            db,
            models_dir=str(tmp_path / "models"),
            profiles_path=str(tmp_path / "profiles.json"),
            queue_maxsize=16,  # RAM alert queue maxsize = 64
        )
        try:
            # Fill all 64 RAM slots + spill 4 alerts into SQLite
            for i in range(68):
                engine.submit_alert(Alert(module="module_b", severity="warning", title=f"Alert-{i}"))
            assert engine.spilled_security_events == 4

            # Even while RAM queue stays full, 1:1 fair alternation MUST drain spilled alerts (64..67)!
            drained_titles: list[str] = []
            for k in range(10):
                item = engine._dequeue_next(timeout=0.05)
                assert item is not None and item[0] == "alert"
                drained_titles.append(item[1].title)
                # Keep RAM queue continuously populated to simulate sustained alert flood!
                engine.submit_alert(Alert(module="module_b", severity="warning", title=f"Fresh-{k}"))

            assert "Alert-64" in drained_titles, f"Spilled alert starved under sustained RAM traffic: {drained_titles}"
            assert "Alert-65" in drained_titles
        finally:
            db.close_all()

    def test_finding_4_production_drift_freezes_baseline_and_persists_across_restarts(self, tmp_path: Path) -> None:
        prof_file = tmp_path / "profiles.json"
        db = MetricsDB(str(tmp_path / "drift_prod.db"))
        try:
            from aurora.telemetry.network_tracker import NetworkTracker
            from aurora.telemetry.process_tracker import ProcessTracker

            engine = DefenseEngine(
                db,
                models_dir=str(tmp_path / "models"),
                profiles_path=prof_file,
                process_tracker=ProcessTracker(process_enumerator=lambda: []),
                network_tracker=NetworkTracker(connection_enumerator=lambda: []),
            )
            # Tighten drift threshold for fast deterministic test while exercising real DefenseEngine path
            engine.profiles._drift_check_interval = 5
            engine.profiles._max_long_term_drift_z = 1.5
            engine.profiles._snapshot_interval_samples = 40

            # 1. Establish mature idle baseline (~4% CPU) via real updates
            for _ in range(35):
                engine.profiles.update("idle", {"cpu_pct": 4.0, "ram_pct": 40.0, "disk_pct": 50.0, "bandwidth_kbps": 10.0}, confidence=0.95, trusted=True)

            # 2. Feed gradual creeping RAM ticks while staying in genuine 'idle' workload
            #    (low CPU/GPU/net so WorkloadEngine classifies 'idle' cleanly while RAM creeps up)
            for step in range(45):
                snap = SystemSnapshotV2(
                    cpu_pct=4.0,
                    ram_pct=min(51.0, 46.0 + step * 0.2),
                    disk_pct=50.0,
                    bandwidth_kbps=10.0,
                    gpu_util_pct=1.0,
                    workload_tag="idle",
                )
                engine.process_snapshot(snap)
                if engine.profiles.is_frozen("idle"):
                    break

            assert engine.profiles.is_frozen("idle") is True
            # Frozen baseline must reject further updates!
            assert engine.profiles.update("idle", {"ram_pct": 52.0}, confidence=0.95, trusted=True) is False

            # 3. Restart simulation: reload from persisted profiles.json -> STILL frozen!
            reloaded = WorkloadProfileStore(prof_file)
            assert reloaded.is_frozen("idle") is True
            assert reloaded.summary()["idle"]["frozen"] is True
            assert reloaded.update("idle", {"ram_pct": 52.0}, confidence=0.95, trusted=True) is False

            # 4. Operator rollback clears freeze and restores ~40% RAM trusted anchor
            assert reloaded.rollback_to_snapshot("idle", index=0) is True
            assert reloaded.is_frozen("idle") is False
            assert reloaded.get_profile("idle").metrics["ram_pct"].ewma_mean < 42.0
        finally:
            db.close_all()

    def test_auto_gate_excludes_temporal_and_requires_create_time(self) -> None:
        from aurora.incidents import Incident
        from aurora.response.policy import SafetyPolicy

        policy = SafetyPolicy()
        # Exact reproduction of live false-positive e15f1ad164ab:
        # 1 real telemetry source ("network_behavior") + 1 statistical echo ("temporal") MUST NOT auto-execute!
        inc_echo = Incident(
            title="Correlated warning incident on python.exe (2 sources)",
            severity="warning",
            confidence=0.94,
            sources=["network_behavior", "temporal"],
            recommended_response={
                "action_type": "suspend_process",
                "target": {
                    "pid": 39872,
                    "name": "python.exe",
                    "exe_path": r"C:\Users\dev\AppData\Local\Programs\Python\Python312\python.exe",
                    "create_time": 1700000000.0,
                },
            },
        )
        assert inc_echo.non_statistical_sources() == ["network_behavior"]
        dec = policy.evaluate(inc_echo, mode="AUTO")
        assert dec.outcome == "require_approval"
        assert "non-statistical" in dec.reason

        # Even with 2 genuine independent sources, missing create_time MUST downgrade suspend_process!
        inc_no_ct = Incident(
            title="Corroborated threat missing create_time",
            severity="critical",
            confidence=0.92,
            sources=["network_behavior", "process_behavior"],
            recommended_response={
                "action_type": "suspend_process",
                "target": {
                    "pid": 4444,
                    "name": "evil.exe",
                    "exe_path": r"C:\Users\dev\Downloads\evil.exe",
                    "create_time": None,
                },
            },
        )
        dec_no_ct = policy.evaluate(inc_no_ct, mode="AUTO")
        assert dec_no_ct.outcome == "require_approval"
        assert "create_time" in dec_no_ct.reason

        # 2 real sources + create_time + high confidence -> allowed!
        inc_ok = Incident(
            title="Corroborated threat with full identity",
            severity="critical",
            confidence=0.92,
            sources=["network_behavior", "process_behavior"],
            recommended_response={
                "action_type": "suspend_process",
                "target": {
                    "pid": 4444,
                    "name": "evil.exe",
                    "exe_path": r"C:\Users\dev\Downloads\evil.exe",
                    "create_time": 1700000000.0,
                },
            },
        )
        assert policy.evaluate(inc_ok, mode="AUTO").outcome == "execute"

    def test_name_allowlist_protects_aurora_and_rejects_temp_masquerades(self) -> None:
        from aurora.response.policy import SafetyPolicy

        policy = SafetyPolicy()
        # Aurora's own companion binaries are always protected
        assert policy.is_protected_process(pid=9999, name="aurora-cli.exe")[0] is True
        assert policy.is_protected_process(pid=9998, name="llama-server.exe")[0] is True
        # Legitimate Windows binary under System32 is protected
        assert policy.is_protected_process(pid=900, name="svchost.exe", exe_path=r"C:\Windows\System32\svchost.exe")[0] is True
        # Path unavailable for a Windows system binary fails closed (protected)
        assert policy.is_protected_process(pid=900, name="svchost.exe", exe_path="")[0] is True
        # Masquerade in user-writable directory MUST NOT bypass containment!
        assert policy.is_protected_process(pid=901, name="svchost.exe", exe_path=r"C:\Users\Public\svchost.exe")[0] is False
        assert policy.is_protected_process(pid=902, name="explorer.exe", exe_path=r"C:\Users\dev\Temp\explorer.exe")[0] is False

    def test_network_analyzer_populates_process_identity_fields(self) -> None:
        from aurora.detect.network_analyzer import NetworkBehaviorAnalyzer
        from aurora.telemetry.network_tracker import ConnectionRecord, NetworkEvent
        from aurora.telemetry.process_tracker import ProcessRecord

        analyzer = NetworkBehaviorAnalyzer()
        proc = ProcessRecord(
            pid=7777,
            ppid=1234,
            name="powershell.exe",
            exe_path=r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            create_time=1766000000.5,
            parent_name="winword.exe",
            ancestry=("winword.exe", "powershell.exe"),
            exe_sha256="deadbeef" * 8,
        )
        conn = ConnectionRecord(
            pid=7777,
            process_name="powershell.exe",
            protocol="tcp",
            local_addr="10.0.0.2",
            local_port=50000,
            remote_addr="203.0.113.10",
            remote_port=4444,
            status="ESTABLISHED",
            first_seen=100.0,
            last_seen=100.0,
        )
        sigs = analyzer.analyze(
            active_connections=[conn],
            network_events=[NetworkEvent(kind="opened", connection=conn, timestamp="2026-12-25T12:00:00Z")],
            processes_by_pid={7777: proc},
            workload="idle",
        )
        assert sigs
        for sig in sigs:
            assert sig.evidence.get("create_time") == 1766000000.5
            assert sig.evidence.get("exe_sha256") == "deadbeef" * 8
