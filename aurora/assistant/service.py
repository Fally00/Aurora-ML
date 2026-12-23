"""Unified AssistantService bridging governor, GPU worker, grounded fallback, and proposals."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any, Optional

from Data.storage import MetricsDB
from aurora.assistant.context import SYSTEM_PROMPT, SafeContextBuilder
from aurora.assistant.grounded import AssistantReply, GroundedAssistant
from aurora.assistant.installer import LLMInstaller
from aurora.assistant.policy import ActionProposal, AssistantPolicy, GovernorDecision
from aurora.assistant.worker import LlamaWorkerManager, WorkerTelemetry
from aurora.incidents import IncidentManager
from aurora.response.actions import ActionRecord
from aurora.response.engine import ResponseEngine
from config import ASSISTANT_POLICY_PATH, LLM_DIR, MACHINE_ID

LOGGER = logging.getLogger(__name__)
_PROPOSAL_LINE_RE = re.compile(r"^\s*PROPOSAL:\s*(\{.*\})\s*$", re.MULTILINE)


class AssistantService:
    """High-level coordinator used by both AssistantScreen (TUI) and `aurora chat` (CLI)."""

    def __init__(
        self,
        storage: MetricsDB,
        *,
        defense_engine: Any = None,
        policy: Optional[AssistantPolicy] = None,
        worker: Optional[LlamaWorkerManager] = None,
        machine_id: str = MACHINE_ID,
    ) -> None:
        self.storage = storage
        self.defense_engine = defense_engine
        self.machine_id = machine_id
        self.policy = policy or AssistantPolicy.load(ASSISTANT_POLICY_PATH)
        self.worker = worker or LlamaWorkerManager(
            policy=self.policy,
            installer=LLMInstaller(LLM_DIR),
        )
        self.context = SafeContextBuilder(
            storage,
            defense_engine=defense_engine,
            worker_provider=self.worker.telemetry,
            machine_id=machine_id,
        )
        self.grounded = GroundedAssistant(self.context)
        self._history: list[dict[str, str]] = []
        self._last_proposals: list[ActionProposal] = []

        if self.defense_engine is not None and hasattr(self.defense_engine, "register_workload_listener"):
            self.defense_engine.register_workload_listener(self.worker.handle_workload_change)

    def _response_engine(self) -> ResponseEngine:
        if self.defense_engine is not None:
            return self.defense_engine.response
        inc_mgr = IncidentManager(self.storage)
        return ResponseEngine(storage=self.storage, incidents=inc_mgr)

    def _current_workload(self) -> str:
        if self.defense_engine is not None:
            return self.defense_engine.state_snapshot().workload
        latest = self.storage.get_latest(self.machine_id)
        return latest.workload_tag if latest else "unknown"

    @property
    def last_proposals(self) -> list[ActionProposal]:
        return list(self._last_proposals)

    def worker_telemetry(self) -> WorkerTelemetry:
        return self.worker.telemetry()

    def open_session(self) -> GovernorDecision:
        """Called when the dedicated assistant screen or `aurora chat` opens."""
        return self.worker.ensure_loaded(workload=self._current_workload())

    def close_session(self) -> bool:
        """Called when the assistant closes — guarantees true 0 MB VRAM unload."""
        self._history.clear()
        return self.worker.unload(reason="session_closed")

    def ask(self, question: str) -> AssistantReply:
        """Answer a question via GPU LLM (when barriers allow) or zero-weight grounded fallback."""
        t0 = time.perf_counter()
        self.worker.check_idle_timeout()
        workload = self._current_workload()
        decision = self.worker.ensure_loaded(workload=workload)

        if not decision.allowed:
            reply = self.grounded.answer(question, governor_reason=decision.reason)
            reply.proposals = self._register_proposals(reply.proposals)
            self._last_proposals = list(reply.proposals)
            return reply

        messages: list[dict[str, str]] = [
            {"role": "system", "content": SYSTEM_PROMPT + "\n\n" + self.context.render_prompt_block()},
            *self._history[-10:],
            {"role": "user", "content": question},
        ]
        try:
            raw_text = self.worker.complete(messages)
        except Exception as exc:
            LOGGER.warning("Local GPU LLM request failed; falling back to grounded assistant: %s", exc)
            reply = self.grounded.answer(question, governor_reason=f"LLM error fallback: {exc}")
            reply.proposals = self._register_proposals(reply.proposals)
            self._last_proposals = list(reply.proposals)
            return reply

        clean_text, parsed_proposals = self._parse_proposals(raw_text)
        registered = self._register_proposals(parsed_proposals)
        self._last_proposals = list(registered)

        self._history.append({"role": "user", "content": question})
        self._history.append({"role": "assistant", "content": clean_text})
        if len(self._history) > 12:
            self._history = self._history[-12:]

        return AssistantReply(
            text=clean_text,
            backend="gpu",
            proposals=registered,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            governor_reason=decision.reason,
        )

    def _parse_proposals(self, text: str) -> tuple[str, list[ActionProposal]]:
        proposals: list[ActionProposal] = []
        for match in _PROPOSAL_LINE_RE.finditer(text):
            try:
                raw = json.loads(match.group(1))
                action_type = str(raw.get("action_type", "")).strip()
                target = raw.get("target")
                if not action_type or not isinstance(target, dict):
                    continue
                proposals.append(
                    ActionProposal(
                        incident_id=str(raw.get("incident_id", "assistant-proposal")),
                        action_type=action_type,
                        target=target,
                        summary=f"{action_type} on {target}",
                        reason=str(raw.get("reason", "Proposed by Aurora Assistant")),
                    )
                )
            except (ValueError, TypeError):
                continue
        clean = _PROPOSAL_LINE_RE.sub("", text).strip()
        return clean or text.strip(), proposals

    def _register_proposals(self, proposals: list[ActionProposal]) -> list[ActionProposal]:
        if not self.policy.allow_action_proposals or not proposals:
            return []
        resp = self._response_engine()
        validated: list[ActionProposal] = []
        for prop in proposals:
            decision, record = resp.propose_action(
                incident_id=prop.incident_id,
                action_type=prop.action_type,
                target=prop.target,
                justification=prop.reason,
                actor="assistant",
            )
            prop.policy_reason = decision.reason
            if decision.outcome == "deny":
                prop.policy_status = "denied"
            elif decision.outcome == "abstain" or record is None:
                prop.policy_status = "abstained"
            else:
                prop.policy_status = "pending"
                prop.action_id = record.action_id
            validated.append(prop)
        return validated

    def approve(self, action_id: str, *, actor: str = "operator") -> ActionRecord:
        return self._response_engine().approve_action(action_id, actor=actor)

    def reject(self, action_id: str, *, actor: str = "operator") -> ActionRecord:
        return self._response_engine().reject_action(action_id, actor=actor)

    def undo(self, action_id: str, *, actor: str = "operator") -> ActionRecord:
        return self._response_engine().undo_action(action_id, actor=actor)
