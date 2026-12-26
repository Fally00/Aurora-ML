"""Tests for Phase 2 read-only assistant status tools, Authenticode gate, and AUTO rate/circuit caps."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from Data.storage import MetricsDB
from aurora.assistant.context import SafeContextBuilder, needs_host_telemetry
from aurora.assistant.grounded import GroundedAssistant
from aurora.assistant.status_tools import SystemStatusToolkit, detect_status_topics
from aurora.incidents import Incident, IncidentManager
from aurora.response.actions import ActionExecutor, ActionRecord, QuarantineVault
from aurora.response.audit import AuditLog
from aurora.response.authenticode import SignatureInfo
from aurora.response.engine import ResponseEngine
from aurora.response.policy import SafetyPolicy


class TestReadOnlyStatusTools:
    def test_topic_detection_and_prompt_injection_safe_context(self, tmp_path: Path) -> None:
        assert "startup" in detect_status_topics("what startup apps run at boot?")
        assert "listening_ports" in detect_status_topics("show open listening ports")
        assert "storage_volumes" in detect_status_topics("how much free space is on my drives?")
        assert "firewall_defender" in detect_status_topics("check windows defender and firewall status")
        assert "services" in detect_status_topics("are windows security services running?")
        assert "health_audit" in detect_status_topics("verify audit chain integrity")
        assert "battery_uptime" in detect_status_topics("what is my uptime and battery?")
        assert detect_status_topics("write a poem about clouds") == []
        assert needs_host_telemetry("what startup apps run at boot?") is True
        assert needs_host_telemetry("write a poem about clouds") is False

        db = MetricsDB(str(tmp_path / "ctx.db"))
        try:
            cb = SafeContextBuilder(db, audit_log_path=str(tmp_path / "audit.jsonl"))
            block = cb.render_prompt_block(max_chars=3800, status_topics=["storage_volumes", "battery_uptime", "health_audit"])
            assert block.count("<UNTRUSTED_TELEMETRY>") == 1
            assert block.count("</UNTRUSTED_TELEMETRY>") == 1
            assert "requested_system_status" in block
            assert "storage_volumes" in block
            assert "battery_uptime" in block
            assert "health_audit" in block

            # GroundedAssistant also answers status queries without GPU LLM!
            grounded = GroundedAssistant(cb)
            reply = grounded.answer("check my battery and uptime")
            assert reply.backend == "grounded"
            assert "battery_uptime" in reply.text
        finally:
            db.close_all()

    def test_toolkit_caches_results(self, tmp_path: Path) -> None:
        tk = SystemStatusToolkit(cache_ttl_seconds=60.0)
        calls = {"n": 0}

        def fake_vols() -> dict:
            calls["n"] += 1
            return {"count": 1, "volumes": [{"mount": "C:\\"}]}

        with patch("aurora.assistant.status_tools.collect_storage_volumes", side_effect=fake_vols):
            r1 = tk.query(["storage_volumes"], audit_log_path=str(tmp_path / "a.jsonl"))
            r2 = tk.query(["storage_volumes"], audit_log_path=str(tmp_path / "a.jsonl"))
        assert calls["n"] == 1
        assert r1 == r2


class TestAuthenticodeAndAutoBlastRadius:
    def test_authenticode_signed_binary_downgrades_auto_to_approval(self) -> None:
        inc = Incident(
            title="Corroborated alert on signed binary",
            severity="warning",
            confidence=0.92,
            sources=["network_behavior", "process_behavior"],
            recommended_response={
                "action_type": "suspend_process",
                "target": {
                    "pid": 5555,
                    "name": "vendor_agent.exe",
                    "exe_path": r"C:\Users\dev\Tools\vendor_agent.exe",
                    "create_time": 1700000000.0,
                },
            },
        )
        signed_pol = SafetyPolicy(signature_checker=lambda _p: SignatureInfo(True, "valid", 0))
        dec_signed = signed_pol.evaluate(inc, mode="AUTO")
        assert dec_signed.outcome == "require_approval"
        assert "Authenticode" in dec_signed.reason

        unsigned_pol = SafetyPolicy(signature_checker=lambda _p: SignatureInfo(False, "unsigned", None))
        dec_unsigned = unsigned_pol.evaluate(inc, mode="AUTO")
        assert dec_unsigned.outcome == "execute"

    def test_auto_rate_limiter_and_failure_circuit_breaker(self, tmp_path: Path) -> None:
        db = MetricsDB(str(tmp_path / "auto_caps.db"))
        try:
            mgr = IncidentManager(db)
            audit = AuditLog(tmp_path / "audit.jsonl")
            pol = SafetyPolicy(signature_checker=lambda _p: SignatureInfo(False, "unsigned", None))

            class _FakeExec(ActionExecutor):
                def __init__(self, fail: bool = False) -> None:
                    super().__init__(vault=QuarantineVault(tmp_path / "vault", policy=pol), policy=pol)
                    self.fail = fail

                def execute(self, record: ActionRecord) -> ActionRecord:
                    if self.fail:
                        raise RuntimeError("simulated execution failure")
                    record.status = "executed"
                    return record

            # 1. Rate cap: max 2 AUTO actions per window -> 3rd downgrades to require_approval!
            resp = ResponseEngine(
                storage=db,
                incidents=mgr,
                policy=pol,
                executor=_FakeExec(fail=False),
                audit_log=audit,
                mode="AUTO",
                mode_config_path=tmp_path / "mode.json",
                emergency_disable_path=tmp_path / "disabled",
                max_auto_actions_per_window=2,
                auto_window_seconds=600.0,
            )

            def _mk_inc(idx: int) -> Incident:
                return Incident(
                    title=f"Threat {idx}",
                    severity="critical",
                    confidence=0.95,
                    sources=["network_behavior", "process_behavior"],
                    recommended_response={
                        "action_type": "suspend_process",
                        "target": {
                            "pid": 2000 + idx,
                            "name": f"bad_{idx}.exe",
                            "exe_path": rf"C:\Users\dev\Downloads\bad_{idx}.exe",
                            "create_time": 1700000000.0 + idx,
                        },
                    },
                )

            d1, r1 = resp.handle_incident(_mk_inc(1))
            d2, r2 = resp.handle_incident(_mk_inc(2))
            d3, r3 = resp.handle_incident(_mk_inc(3))
            assert d1.outcome == "execute" and r1 is not None and r1.status == "executed"
            assert d2.outcome == "execute" and r2 is not None and r2.status == "executed"
            assert d3.outcome == "require_approval" and r3 is not None and r3.status == "pending"
            assert "rate-limited" in d3.reason

            # 2. Circuit breaker: 3 consecutive AUTO failures trip emergency_disable()!
            db2 = MetricsDB(str(tmp_path / "auto_trip.db"))
            try:
                mgr2 = IncidentManager(db2)
                resp2 = ResponseEngine(
                    storage=db2,
                    incidents=mgr2,
                    policy=pol,
                    executor=_FakeExec(fail=True),
                    audit_log=AuditLog(tmp_path / "audit2.jsonl"),
                    mode="AUTO",
                    mode_config_path=tmp_path / "mode2.json",
                    emergency_disable_path=tmp_path / "disabled2",
                    max_auto_actions_per_window=10,
                    auto_failure_trip_count=3,
                )
                for idx in range(3):
                    resp2.handle_incident(_mk_inc(10 + idx))
                assert resp2.emergency_disabled is True
                assert resp2.mode == "OBSERVE"
            finally:
                db2.close_all()
        finally:
            db.close_all()
