"""Autonomous response coordinator: modes, approvals, undo, TTL expiry, and panic disable."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional

from Data.storage import MetricsDB
from aurora.incidents import Incident, IncidentManager
from aurora.response.actions import ActionExecutor, ActionRecord, QuarantineVault
from aurora.response.audit import AuditLog
from aurora.response.policy import OperatingMode, PolicyDecision, SafetyPolicy, VALID_MODES
from config import AUDIT_LOG_PATH, AUTONOMY_CONFIG_PATH, EMERGENCY_DISABLE_FILE, QUARANTINE_DIR

LOGGER = logging.getLogger(__name__)

# Actions automatically reverted during emergency_disable(revert_active=True) to
# restore system availability immediately. `quarantine_file` is intentionally excluded
# so panic mode never automatically releases a potentially malicious file back onto disk
# unless the operator explicitly passes include_quarantine=True or runs undo_action().
EMERGENCY_AUTO_REVERT_ACTIONS: frozenset[str] = frozenset({
    "suspend_process",
    "block_endpoint",
})

RESPONSE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS response_actions (
    action_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    target_json TEXT NOT NULL,
    justification TEXT NOT NULL,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    executed_at TEXT,
    reverted_at TEXT,
    expires_at_epoch REAL,
    undo_metadata_json TEXT NOT NULL,
    evidence_snapshot_json TEXT NOT NULL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_response_actions_incident ON response_actions(incident_id);
CREATE INDEX IF NOT EXISTS idx_response_actions_status ON response_actions(status);
"""


class ResponseEngine:
    """Manages OBSERVE / ASSIST / AUTO response lifecycle with strict safety and auditability."""

    def __init__(
        self,
        *,
        storage: MetricsDB,
        incidents: IncidentManager,
        policy: Optional[SafetyPolicy] = None,
        executor: Optional[ActionExecutor] = None,
        audit_log: Optional[AuditLog] = None,
        mode: OperatingMode = "OBSERVE",
        mode_config_path: str | Path = AUTONOMY_CONFIG_PATH,
        emergency_disable_path: str | Path = EMERGENCY_DISABLE_FILE,
        quarantine_dir: str | Path = QUARANTINE_DIR,
        audit_log_path: str | Path = AUDIT_LOG_PATH,
        max_auto_actions_per_window: int = 2,
        auto_window_seconds: float = 600.0,
        auto_failure_trip_count: int = 3,
    ) -> None:
        self._storage = storage
        self._incidents = incidents
        self.policy = policy or SafetyPolicy()
        self.executor = executor or ActionExecutor(
            vault=QuarantineVault(quarantine_dir, policy=self.policy),
            policy=self.policy,
        )
        self.audit = audit_log or AuditLog(audit_log_path)
        self._mode_config_path = Path(mode_config_path)
        self._emergency_file = Path(emergency_disable_path)
        self._max_auto_per_window = max(1, int(max_auto_actions_per_window))
        self._auto_window_seconds = max(10.0, float(auto_window_seconds))
        self._auto_failure_trip_count = max(1, int(auto_failure_trip_count))
        self._auto_exec_timestamps: list[float] = []
        self._consecutive_auto_failures: int = 0
        self._lock = threading.Lock()
        self._exec_lock = threading.RLock()
        self._action_locks_guard = threading.Lock()
        self._action_locks: dict[str, threading.RLock] = {}
        self._mode: OperatingMode = mode
        self._emergency_disabled: bool = self._emergency_file.exists()
        self._init_schema()
        self._load_mode()
        if self._emergency_disabled:
            self._mode = "OBSERVE"

    def _init_schema(self) -> None:
        conn = self._storage.connection()
        conn.executescript(RESPONSE_SCHEMA_SQL)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
            (5, time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "Aurora response actions schema"),
        )
        conn.commit()

    def _load_mode(self) -> None:
        if not self._mode_config_path.exists():
            return
        try:
            raw = json.loads(self._mode_config_path.read_text(encoding="utf-8"))
            saved = str(raw.get("mode", "OBSERVE")).upper()
            if saved in VALID_MODES:
                self._mode = saved  # type: ignore[assignment]
        except (OSError, ValueError):
            pass

    def _save_mode(self) -> None:
        try:
            self._mode_config_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._mode_config_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"mode": self._mode}, indent=2), encoding="utf-8")
            os.replace(tmp, self._mode_config_path)
        except OSError as exc:
            LOGGER.warning("Could not persist autonomy mode: %s", exc)

    @property
    def mode(self) -> OperatingMode:
        with self._lock:
            return "OBSERVE" if self._emergency_disabled else self._mode

    @property
    def emergency_disabled(self) -> bool:
        with self._lock:
            return self._emergency_disabled or self._emergency_file.exists()

    def set_mode(self, new_mode: str, *, actor: str = "operator") -> OperatingMode:
        normalized = new_mode.strip().upper()
        if normalized not in VALID_MODES:
            raise ValueError(f"Unsupported operating mode: {new_mode!r} (choose OBSERVE, ASSIST, or AUTO)")
        with self._lock:
            if self._emergency_disabled and normalized != "OBSERVE":
                raise RuntimeError("Emergency autonomous disable is active; run reset_emergency_disable() first")
            old = self._mode
            self._mode = normalized  # type: ignore[assignment]
            self._save_mode()
        self.audit.append(
            event_type="mode_change",
            mode=self._mode,
            actor=actor,
            summary=f"Operating mode changed from {old} to {self._mode}",
            details={"old_mode": old, "new_mode": self._mode},
        )
        return self._mode

    def _action_lock(self, action_id: str) -> threading.RLock:
        """Return a per-action reentrant lock to serialize state transitions for one action."""
        with self._action_locks_guard:
            lock = self._action_locks.get(action_id)
            if lock is None:
                lock = threading.RLock()
                self._action_locks[action_id] = lock
            return lock

    def emergency_disable(
        self,
        *,
        actor: str = "operator",
        revert_active: bool = False,
        include_quarantine: bool = False,
    ) -> int:
        """Immediately halt all autonomous actions, force OBSERVE, and cancel ALL pending approvals.

        When ``revert_active=True``, automatically reverts active availability-impacting
        containment (``suspend_process``, ``block_endpoint``) while keeping quarantined
        files safely vaulted unless ``include_quarantine=True`` is explicitly requested.
        """
        reverted_ids: list[str] = []
        retained_quarantines: list[str] = []
        persist_error: Optional[OSError] = None
        with self._exec_lock:
            with self._lock:
                self._emergency_disabled = True
                self._mode = "OBSERVE"
                self._save_mode()
                try:
                    self._emergency_file.parent.mkdir(parents=True, exist_ok=True)
                    tmp_marker = self._emergency_file.with_suffix(".tmp")
                    tmp_marker.write_text("EMERGENCY_DISABLED\n", encoding="utf-8")
                    os.replace(tmp_marker, self._emergency_file)
                except OSError as exc:
                    persist_error = exc
                    LOGGER.error("Failed to durably persist emergency disable marker: %s", exc)

            # Cancel EVERY pending action in the database (no 200-row cap!).
            cancelled = 0
            for rec in self._list_actions_by_status("pending"):
                with self._action_lock(rec.action_id):
                    fresh = self.get_action(rec.action_id)
                    if fresh is None or fresh.status != "pending":
                        continue
                    fresh.status = "cancelled"
                    fresh.error = "cancelled by emergency disable"
                    self._save_action(fresh)
                    self._incidents.update_response_status(fresh.incident_id, "abstained")
                    cancelled += 1

            if revert_active:
                allowed_revert = (
                    EMERGENCY_AUTO_REVERT_ACTIONS | {"quarantine_file"}
                    if include_quarantine
                    else EMERGENCY_AUTO_REVERT_ACTIONS
                )
                for rec in self._list_actions_by_status("executed"):
                    if rec.action_type not in allowed_revert:
                        retained_quarantines.append(rec.action_id)
                        continue
                    try:
                        self.undo_action(rec.action_id, actor=actor)
                        reverted_ids.append(rec.action_id)
                    except Exception as exc:
                        LOGGER.warning("Could not revert action %s during emergency disable: %s", rec.action_id, exc)

        self.audit.append(
            event_type="error" if persist_error is not None else "emergency_disable",
            mode="OBSERVE",
            actor=actor,
            summary=(
                f"Emergency disable engaged in memory (durable marker persistence FAILED: {persist_error})"
                if persist_error is not None
                else (
                    f"Emergency disable engaged (cancelled {cancelled} pending, "
                    f"reverted {len(reverted_ids)} active, retained {len(retained_quarantines)} quarantined)"
                )
            ),
            details={
                "durable_persistence": persist_error is None,
                "persistence_error": str(persist_error) if persist_error is not None else None,
                "cancelled_pending": cancelled,
                "revert_active": revert_active,
                "include_quarantine": include_quarantine,
                "reverted_actions": reverted_ids,
                "retained_quarantines": retained_quarantines,
            },
        )
        if persist_error is not None:
            raise RuntimeError(
                f"Emergency disable engaged in memory (cancelled {cancelled} pending), "
                f"but durable panic marker could not be persisted: {persist_error}"
            ) from persist_error
        return cancelled

    def reset_emergency_disable(self, *, actor: str = "operator") -> None:
        with self._exec_lock, self._lock:
            self._emergency_disabled = False
            if self._emergency_file.exists():
                self._emergency_file.unlink(missing_ok=True)
        self.audit.append(
            event_type="mode_change",
            mode="OBSERVE",
            actor=actor,
            summary="Emergency disable cleared; remaining in OBSERVE mode until operator switches",
        )

    def handle_incident(self, incident: Incident) -> tuple[PolicyDecision, Optional[ActionRecord]]:
        """Evaluate an incident under the current mode and policy."""
        current_mode = self.mode
        decision = self.policy.evaluate(
            incident,
            mode=current_mode,
            emergency_disabled=self.emergency_disabled,
        )
        rec_info = incident.recommended_response or {}
        target = dict(rec_info.get("target") or {})

        if decision.outcome == "abstain":
            if decision.action_type != "none":
                self._incidents.update_response_status(incident.id, "abstained")
                self.audit.append(
                    event_type="abstain",
                    mode=current_mode,
                    incident_id=incident.id,
                    action_type=decision.action_type,
                    summary=decision.reason,
                    details={"checks_passed": decision.checks_passed, "checks_failed": decision.checks_failed},
                )
            return decision, None

        if decision.outcome == "deny":
            self._incidents.update_response_status(incident.id, "denied")
            self.audit.append(
                event_type="deny",
                mode=current_mode,
                incident_id=incident.id,
                action_type=decision.action_type,
                summary=decision.reason,
                details={"target": target, "checks_failed": decision.checks_failed},
            )
            return decision, None

        # Avoid duplicate pending/executed action for the same incident & action type.
        existing = self._find_open_action(incident.id, decision.action_type)
        if existing is not None:
            return decision, existing

        action_record = ActionRecord(
            incident_id=incident.id,
            action_type=decision.action_type,
            target=target,
            justification=f"{decision.reason} | {rec_info.get('reason', '')}".strip(" |"),
            mode=current_mode,
            status="pending",
            evidence_snapshot=dict(incident.evidence_snapshot or incident.to_dict()),
        )

        if decision.outcome == "require_approval":
            self._save_action(action_record)
            self._incidents.update_response_status(incident.id, "pending_approval")
            self.audit.append(
                event_type="pending",
                mode=current_mode,
                incident_id=incident.id,
                action_id=action_record.action_id,
                action_type=action_record.action_type,
                summary=decision.reason,
                details={"target": target},
            )
            return decision, action_record

        # decision.outcome == "execute" (AUTO policy satisfied) — enforce blast-radius rate cap!
        now_m = time.monotonic()
        with self._lock:
            cutoff = now_m - self._auto_window_seconds
            self._auto_exec_timestamps = [ts for ts in self._auto_exec_timestamps if ts >= cutoff]
            rate_limited = len(self._auto_exec_timestamps) >= self._max_auto_per_window
        if rate_limited:
            downgraded = PolicyDecision(
                "require_approval",
                decision.action_type,
                (
                    f"AUTO rate-limited (max {self._max_auto_per_window} autonomous actions per "
                    f"{int(self._auto_window_seconds)}s); downgraded to operator approval."
                ),
                checks_passed=decision.checks_passed,
                checks_failed=[*decision.checks_failed, "auto_rate_limit_reached"],
            )
            self._save_action(action_record)
            self._incidents.update_response_status(incident.id, "pending_approval")
            self.audit.append(
                event_type="pending",
                mode=current_mode,
                incident_id=incident.id,
                action_id=action_record.action_id,
                action_type=action_record.action_type,
                summary=downgraded.reason,
                details={"target": target},
            )
            return downgraded, action_record

        result = self._execute_and_record(action_record, actor="aurora-auto")
        should_trip = False
        with self._lock:
            if result.status == "executed":
                self._auto_exec_timestamps.append(time.monotonic())
                self._consecutive_auto_failures = 0
            elif result.status == "failed":
                self._consecutive_auto_failures += 1
                should_trip = self._consecutive_auto_failures >= self._auto_failure_trip_count
        if should_trip:
            LOGGER.error(
                "Tripping emergency disable after %d consecutive AUTO failures",
                self._auto_failure_trip_count,
            )
            try:
                self.emergency_disable(actor="aurora-circuit-breaker", revert_active=False)
            except RuntimeError as exc:
                LOGGER.error("Circuit-breaker panic persistence failed: %s", exc)
        return decision, result

    def propose_action(
        self,
        *,
        incident_id: str,
        action_type: str,
        target: dict[str, Any],
        justification: str,
        actor: str = "assistant",
    ) -> tuple[PolicyDecision, Optional[ActionRecord]]:
        """Validate and queue a reversible action proposal for explicit operator approval.

        Never executes immediately — always passes through ``SafetyPolicy`` and
        requires ``approve_action()`` before touching the host.
        """
        existing_inc = self._incidents.get_incident(incident_id)
        proposal_source = "assistant_proposal" if actor == "assistant" else "operator_manual"
        if existing_inc is not None:
            eval_inc = Incident(
                id=existing_inc.id,
                title=existing_inc.title,
                severity=existing_inc.severity,
                confidence=max(existing_inc.confidence, self.policy.assist_confidence_threshold),
                sources=list(existing_inc.sources) or [proposal_source],
                process_info=dict(existing_inc.process_info),
                related_files=list(existing_inc.related_files),
                related_network=list(existing_inc.related_network),
                recommended_response={
                    "action_type": action_type,
                    "target": dict(target),
                    "reason": justification,
                },
                evidence_snapshot=dict(existing_inc.evidence_snapshot),
            )
        else:
            # Never fabricate telemetry sources! Tag explicitly as non-telemetry proposal
            # so it can only enter ASSIST (human-approval-required) and never AUTO.
            eval_inc = Incident(
                id=incident_id,
                title=f"Proposed {action_type}",
                severity="warning",
                confidence=self.policy.assist_confidence_threshold,
                sources=[proposal_source],
                recommended_response={
                    "action_type": action_type,
                    "target": dict(target),
                    "reason": justification,
                },
            )

        decision = self.policy.evaluate(
            eval_inc,
            mode="ASSIST",
            emergency_disabled=self.emergency_disabled,
            explicit_approval=False,
            manual_proposal=True,
        )
        if decision.outcome == "deny":
            self.audit.append(
                event_type="deny",
                mode=self.mode,
                actor=actor,
                incident_id=incident_id,
                action_type=action_type,
                summary=f"Proposal denied: {decision.reason}",
                details={"target": target, "checks_failed": decision.checks_failed},
            )
            return decision, None

        if decision.outcome == "abstain":
            self.audit.append(
                event_type="abstain",
                mode=self.mode,
                actor=actor,
                incident_id=incident_id,
                action_type=action_type,
                summary=f"Proposal abstained: {decision.reason}",
                details={"target": target, "checks_failed": decision.checks_failed},
            )
            return decision, None

        existing = self._find_open_action(incident_id, action_type)
        if existing is not None:
            return decision, existing

        record = ActionRecord(
            incident_id=incident_id,
            action_type=action_type,
            target=dict(target),
            justification=justification,
            mode="ASSIST",
            status="pending",
            evidence_snapshot=dict(eval_inc.evidence_snapshot or {"proposed_by": actor, "target": target}),
        )
        self._save_action(record)
        if existing_inc is not None:
            self._incidents.update_response_status(incident_id, "pending_approval")
        self.audit.append(
            event_type="pending",
            mode=self.mode,
            actor=actor,
            incident_id=incident_id,
            action_id=record.action_id,
            action_type=action_type,
            summary=f"Assistant proposed {action_type}: {justification}",
            details={"target": target},
        )
        return decision, record

    def approve_action(self, action_id_or_incident_id: str, *, actor: str = "operator") -> ActionRecord:
        """Explicitly approve and execute a pending ASSIST/downgraded action."""
        with self._exec_lock:
            # Mandatory execution precondition: NEVER bypass emergency disable during approval!
            if self.emergency_disabled:
                msg = "Emergency autonomous disable is active; approval execution blocked."
                self.audit.append(
                    event_type="deny",
                    mode="OBSERVE",
                    actor=actor,
                    action_id=action_id_or_incident_id,
                    summary=msg,
                )
                raise PermissionError(msg)

            record = self.get_action(action_id_or_incident_id)
            if record is None:
                # Also accept incident_id for convenience (searches all pending actions).
                matches = [
                    a for a in self._list_actions_by_status("pending")
                    if a.incident_id == action_id_or_incident_id
                ]
                if not matches:
                    raise KeyError(f"No pending action found for {action_id_or_incident_id!r}")
                record = matches[0]
            if record.status != "pending":
                raise ValueError(f"Action {record.action_id} is {record.status}, not pending")

            with self._action_lock(record.action_id):
                fresh = self.get_action(record.action_id)
                if fresh is None or fresh.status != "pending":
                    raise ValueError(f"Action {record.action_id} is no longer pending")
                record = fresh

                # ALWAYS validate the exact ActionRecord action_type + target (never rely on
                # incident.recommended_response which could differ or be absent!).
                # Never fabricate telemetry corroboration sources.
                stored_inc = self._incidents.get_incident(record.incident_id)
                validation_inc = Incident(
                    id=record.incident_id,
                    title=stored_inc.title if stored_inc is not None else f"Approved {record.action_type}",
                    severity=stored_inc.severity if stored_inc is not None else "warning",
                    confidence=(
                        max(stored_inc.confidence, self.policy.assist_confidence_threshold)
                        if stored_inc is not None
                        else self.policy.assist_confidence_threshold
                    ),
                    sources=(
                        list(stored_inc.sources)
                        if (stored_inc is not None and stored_inc.sources)
                        else ["operator_manual"]
                    ),
                    process_info=dict(stored_inc.process_info) if stored_inc is not None else {},
                    related_files=list(stored_inc.related_files) if stored_inc is not None else [],
                    related_network=list(stored_inc.related_network) if stored_inc is not None else [],
                    recommended_response={
                        "action_type": record.action_type,
                        "target": dict(record.target),
                        "reason": record.justification,
                    },
                    evidence_snapshot=dict(record.evidence_snapshot),
                )
                decision = self.policy.evaluate(
                    validation_inc,
                    mode="ASSIST",
                    emergency_disabled=self.emergency_disabled,
                    explicit_approval=True,
                    manual_proposal=True,
                )
                if decision.outcome in {"deny", "abstain"}:
                    record.status = "denied" if decision.outcome == "deny" else "cancelled"
                    record.error = decision.reason
                    self._save_action(record)
                    self.audit.append(
                        event_type="deny" if decision.outcome == "deny" else "abstain",
                        mode=self.mode,
                        actor=actor,
                        incident_id=record.incident_id,
                        action_id=record.action_id,
                        action_type=record.action_type,
                        summary=decision.reason,
                        details={"target": record.target, "checks_failed": decision.checks_failed},
                    )
                    raise PermissionError(decision.reason)

                return self._execute_and_record(record, actor=actor)

    def reject_action(self, action_id: str, *, actor: str = "operator") -> ActionRecord:
        with self._exec_lock, self._action_lock(action_id):
            record = self.get_action(action_id)
            if record is None:
                raise KeyError(f"Action {action_id!r} not found")
            if record.status != "pending":
                raise ValueError(f"Action {action_id} is {record.status}, not pending")
            record.status = "cancelled"
            self._save_action(record)
            self._incidents.update_response_status(record.incident_id, "abstained")
            self.audit.append(
                event_type="abstain",
                mode=self.mode,
                actor=actor,
                incident_id=record.incident_id,
                action_id=record.action_id,
                action_type=record.action_type,
                summary="Operator rejected recommended action",
            )
            return record

    def undo_action(self, action_id: str, *, actor: str = "operator") -> ActionRecord:
        """One-command serialized reversible undo for any executed containment action."""
        with self._exec_lock, self._action_lock(action_id):
            record = self.get_action(action_id)
            if record is None:
                raise KeyError(f"Action {action_id!r} not found")
            if record.status != "executed":
                raise ValueError(f"Action {action_id} is {record.status} and cannot be undone")
            try:
                self.executor.undo(record)
            except Exception as exc:
                record.error = f"undo failed: {exc}"
                self._save_action(record)
                self.audit.append(
                    event_type="error",
                    mode=self.mode,
                    actor=actor,
                    incident_id=record.incident_id,
                    action_id=record.action_id,
                    action_type=record.action_type,
                    summary=f"Undo failed: {exc}",
                )
                raise
            self._save_action(record)
            self._incidents.update_response_status(record.incident_id, "reverted")
            should_trip = False
            if actor != "aurora-ttl" and record.mode == "AUTO":
                with self._lock:
                    self._consecutive_auto_failures += 1
                    should_trip = self._consecutive_auto_failures >= self._auto_failure_trip_count
            self.audit.append(
                event_type="undo",
                mode=self.mode,
                actor=actor,
                incident_id=record.incident_id,
                action_id=record.action_id,
                action_type=record.action_type,
                summary=f"Reverted {record.action_type} ({record.action_id})",
                details={"undo_metadata": record.undo_metadata},
            )
            if should_trip:
                LOGGER.error(
                    "Tripping emergency disable after %d consecutive AUTO failures/reverts",
                    self._auto_failure_trip_count,
                )
                try:
                    self.emergency_disable(actor="aurora-circuit-breaker", revert_active=False)
                except RuntimeError as exc:
                    LOGGER.error("Circuit-breaker panic persistence failed: %s", exc)
            return record

    def expire_timed_actions(self, *, now_epoch: Optional[float] = None) -> int:
        """Automatically revert temporary blocks whose TTL has elapsed."""
        now = time.time() if now_epoch is None else now_epoch
        reverted = 0
        for rec in self.list_actions(limit=200):
            if rec.status == "executed" and rec.expires_at_epoch is not None and now >= rec.expires_at_epoch:
                try:
                    self.undo_action(rec.action_id, actor="aurora-ttl")
                    reverted += 1
                except Exception as exc:
                    LOGGER.warning("TTL auto-revert failed for %s: %s", rec.action_id, exc)
        return reverted

    def _execute_and_record(self, record: ActionRecord, *, actor: str) -> ActionRecord:
        with self._exec_lock:
            if self.emergency_disabled:
                msg = "Emergency autonomous disable is active; execution aborted."
                record.status = "cancelled"
                record.error = msg
                self._save_action(record)
                self.audit.append(
                    event_type="deny",
                    mode="OBSERVE",
                    actor=actor,
                    incident_id=record.incident_id,
                    action_id=record.action_id,
                    action_type=record.action_type,
                    summary=msg,
                )
                return record

            # Persist the pre-action record + evidence snapshot BEFORE executing host action.
            self._save_action(record)
            try:
                self.executor.execute(record)
            except Exception as exc:
                record.status = "failed"
                record.error = str(exc)
                self._save_action(record)
                self.audit.append(
                    event_type="error",
                    mode=self.mode,
                    actor=actor,
                    incident_id=record.incident_id,
                    action_id=record.action_id,
                    action_type=record.action_type,
                    summary=f"Execution failed: {exc}",
                    details={"target": record.target},
                )
                return record

            self._save_action(record)
            self._incidents.update_response_status(record.incident_id, "executed")
            self.audit.append(
                event_type="execute",
                mode=self.mode,
                actor=actor,
                incident_id=record.incident_id,
                action_id=record.action_id,
                action_type=record.action_type,
                summary=f"Executed reversible {record.action_type}: {record.justification}",
                details={"target": record.target, "undo_metadata": record.undo_metadata},
            )
            return record

    def _find_open_action(self, incident_id: str, action_type: str) -> Optional[ActionRecord]:
        row = self._storage.connection().execute(
            """SELECT * FROM response_actions
               WHERE incident_id = ? AND action_type = ? AND status IN ('pending', 'executed')
               LIMIT 1""",
            (incident_id, action_type),
        ).fetchone()
        return self._row_to_action(row) if row is not None else None

    def _save_action(self, rec: ActionRecord) -> None:
        conn = self._storage.connection()
        conn.execute(
            """INSERT INTO response_actions (
                   action_id, incident_id, action_type, target_json, justification,
                   mode, status, created_at, executed_at, reverted_at, expires_at_epoch,
                   undo_metadata_json, evidence_snapshot_json, error
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(action_id) DO UPDATE SET
                   status=excluded.status,
                   executed_at=excluded.executed_at,
                   reverted_at=excluded.reverted_at,
                   expires_at_epoch=excluded.expires_at_epoch,
                   undo_metadata_json=excluded.undo_metadata_json,
                   error=excluded.error
            """,
            (
                rec.action_id,
                rec.incident_id,
                rec.action_type,
                json.dumps(rec.target, ensure_ascii=False),
                rec.justification,
                rec.mode,
                rec.status,
                rec.created_at,
                rec.executed_at,
                rec.reverted_at,
                rec.expires_at_epoch,
                json.dumps(rec.undo_metadata, ensure_ascii=False),
                json.dumps(rec.evidence_snapshot, ensure_ascii=False),
                rec.error,
            ),
        )
        conn.commit()

    def get_action(self, action_id: str) -> Optional[ActionRecord]:
        row = self._storage.connection().execute(
            "SELECT * FROM response_actions WHERE action_id = ?", (action_id,)
        ).fetchone()
        return self._row_to_action(row) if row is not None else None

    def list_actions(self, limit: int = 100) -> list[ActionRecord]:
        rows = self._storage.connection().execute(
            "SELECT * FROM response_actions ORDER BY created_at DESC LIMIT ?", (max(0, limit),)
        ).fetchall()
        return [self._row_to_action(row) for row in rows]

    def _list_actions_by_status(self, status: str) -> list[ActionRecord]:
        rows = self._storage.connection().execute(
            "SELECT * FROM response_actions WHERE status = ? ORDER BY created_at DESC",
            (status,),
        ).fetchall()
        return [self._row_to_action(row) for row in rows]

    @staticmethod
    def _row_to_action(row: Any) -> ActionRecord:
        return ActionRecord(
            action_id=row["action_id"],
            incident_id=row["incident_id"],
            action_type=row["action_type"],
            target=json.loads(row["target_json"]),
            justification=row["justification"],
            mode=row["mode"],
            status=row["status"],
            created_at=row["created_at"],
            executed_at=row["executed_at"],
            reverted_at=row["reverted_at"],
            expires_at_epoch=row["expires_at_epoch"],
            undo_metadata=json.loads(row["undo_metadata_json"]),
            evidence_snapshot=json.loads(row["evidence_snapshot_json"]),
            error=row["error"],
        )
