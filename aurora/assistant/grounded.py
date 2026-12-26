"""Zero-weight deterministic grounded assistant over live Aurora telemetry and incidents."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from aurora.assistant.context import SafeContextBuilder
from aurora.assistant.policy import ActionProposal


@dataclass
class AssistantReply:
    """Structured response returned by either the GPU LLM or GroundedAssistant."""

    text: str
    backend: Literal["gpu", "grounded"]
    proposals: list[ActionProposal] = field(default_factory=list)
    latency_ms: float = 0.0
    governor_reason: str = ""


class GroundedAssistant:
    """Zero-RAM/zero-VRAM deterministic Q&A and proposal generator over real Aurora data."""

    def __init__(self, context_builder: SafeContextBuilder) -> None:
        self._ctx = context_builder

    def answer(self, question: str, *, governor_reason: str = "") -> AssistantReply:
        t0 = time.perf_counter()
        q = (question or "").strip().lower()
        data = self._ctx.build_dict()
        proposals: list[ActionProposal] = []

        if not q:
            return AssistantReply(
                text="Ask me about system status, CPU/GPU/RAM, active incidents, alerts, processes, models, or proposed fixes.",
                backend="grounded",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                governor_reason=governor_reason,
            )

        # 0. Greetings / conversational check-ins when running in grounded fallback
        tokens = set(q.replace("?", "").replace("!", "").replace(".", "").split())
        if tokens and tokens <= {"hi", "hello", "hey", "yo", "sup", "hola", "greetings", "morning", "evening", "thanks", "thank", "you", "ok", "okay"}:
            note = f" ({governor_reason})" if governor_reason else ""
            text = (
                f"Hey! Aurora-4B is currently paused on GPU{note}, so I'm replying in lightweight mode. "
                "I can still check your live CPU/RAM/GPU usage, running processes, alerts, or incidents right now — "
                "or once GPU VRAM is available, I'll switch back to full conversational AI."
            )
            return AssistantReply(
                text=text,
                backend="grounded",
                proposals=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                governor_reason=governor_reason,
            )

        # 0b. Dedicated read-only system status queries (startup, ports, adapters, volumes, services, firewall, audit, battery)
        extra_status = self._ctx.query_status_topics(question)
        if extra_status:
            parts = []
            for topic, payload in extra_status.items():
                parts.append(f"[{topic}] {payload}")
            return AssistantReply(
                text="Live read-only system status:\n" + "\n".join(parts),
                backend="grounded",
                proposals=[],
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                governor_reason=governor_reason,
            )

        # 1. Incident / threat / malicious / remove / quarantine / fix queries
        if any(k in q for k in ("incident", "suspicious", "malicious", "threat", "remove", "quarantine", "fix", "virus", "malware", "warning", "alert")):
            text, proposals = self._answer_incidents_and_alerts(data, ask_fix=any(k in q for k in ("remove", "quarantine", "fix", "block", "suspend", "stop")))
        # 2. CPU / GPU / RAM / VRAM / process / resource queries
        elif any(k in q for k in ("cpu", "gpu", "vram", "ram", "mem", "disk", "net", "process", "running", "spike", "heavy")):
            text = self._answer_resources(data)
        # 3. ML models / workload / baseline queries
        elif any(k in q for k in ("model", "ml", "workload", "baseline", "train")):
            text = self._answer_models_and_workload(data)
        # 4. Action / audit / undo / mode queries
        elif any(k in q for k in ("action", "audit", "undo", "approve", "mode", "history")):
            text = self._answer_actions_and_audit(data)
        # 5. General status / summary
        else:
            text, proposals = self._answer_summary(data)

        return AssistantReply(
            text=text,
            backend="grounded",
            proposals=proposals,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            governor_reason=governor_reason,
        )

    def _extract_proposals(self, incidents: list[dict[str, Any]]) -> list[ActionProposal]:
        found: list[ActionProposal] = []
        for inc in incidents[:3]:
            if inc.get("status") in {"executed", "dismissed", "marked_normal"}:
                continue
            rec = inc.get("recommended_response") or {}
            action_type = str(rec.get("action_type", "none"))
            if action_type == "none":
                continue
            target = dict(rec.get("target") or {})
            found.append(
                ActionProposal(
                    incident_id=str(inc.get("full_id") or inc.get("id")),
                    action_type=action_type,
                    target=target,
                    summary=f"{action_type} on {target} (incident {inc['id']})",
                    reason=str(rec.get("reason") or inc.get("title") or "Recommended by Aurora correlator"),
                )
            )
        return found

    def _answer_incidents_and_alerts(
        self, data: dict[str, Any], *, ask_fix: bool
    ) -> tuple[str, list[ActionProposal]]:
        incidents = data.get("incidents", [])
        alerts = data.get("recent_alerts", [])
        proposals = self._extract_proposals(incidents)

        if incidents:
            lines = [f"Found {len(incidents)} recorded incident(s) (mode={data['mode']}, workload={data['workload']}):"]
            for inc in incidents[:3]:
                lines.append(
                    f"- [{inc['id']}] {inc['severity'].upper()} conf={inc['confidence']:.2f} "
                    f"status={inc['status']} sources={','.join(inc['sources'])}: {inc['title']}"
                )
                if inc.get("explanation"):
                    lines.append(f"  {inc['explanation']}")
            if proposals:
                lines.append(
                    "Proposed reversible containment action(s) queued below — approve explicitly to execute (undoable)."
                )
            elif ask_fix:
                lines.append(
                    "No incident currently meets corroboration requirements for automated containment; review evidence first."
                )
            return "\n".join(lines), proposals

        if alerts:
            lines = [f"No correlated security incidents, but {len(alerts)} recent alert(s) exist:"]
            for a in alerts[:5]:
                path_part = f" ({a['path']})" if a.get("path") else ""
                lines.append(f"- [{a['severity'].upper()}] {a['title']}{path_part} (x{a['grouped_count']})")
            return "\n".join(lines), []

        return (
            f"All clear: 0 active incidents and 0 recent alerts (mode={data['mode']}, "
            f"workload={data['workload']}, status={data['behavioral_status']})."
        ), []

    def _answer_resources(self, data: dict[str, Any]) -> str:
        snap = data.get("latest_snapshot") or {}
        if not snap:
            return "No telemetry snapshots recorded in SQLite yet."
        gpu_part = (
            f"GPU {snap['gpu_util_pct']:.1f}% ({snap['gpu_mem_used_mb']:.0f}/{snap['gpu_mem_total_mb']:.0f} MB VRAM, {snap['gpu_temp_c']}°C)"
            if snap.get("gpu_util_pct") is not None
            else "GPU N/A"
        )
        procs = ", ".join(f"{p['name']}({p['cpu_pct']}%)" for p in snap.get("top_cpu_processes", [])[:4]) or "none"
        return (
            f"Latest snapshot ({snap['timestamp']}, workload={data['workload']}):\n"
            f"- CPU: {snap['cpu_pct']}% | RAM: {snap['ram_pct']}% ({snap['ram_used_mb']:.0f}/{snap['ram_total_mb']:.0f} MB) | Disk: {snap['disk_pct']}%\n"
            f"- {gpu_part} | Net: {snap['bandwidth_kbps']} kbps\n"
            f"- Top CPU processes: {procs}\n"
            f"- Aurora host RSS: {data['aurora_rss_mb']} MB"
        )

    def _answer_models_and_workload(self, data: dict[str, Any]) -> str:
        ml = data.get("ml_status") or {}
        return (
            f"Workload: {data['workload']} (confidence {data['workload_confidence']:.2f}, state={data['behavioral_status']}).\n"
            f"ML status: {ml.get('state', 'baseline-only')} | details: {ml}"
        )

    def _answer_actions_and_audit(self, data: dict[str, Any]) -> str:
        actions = data.get("recent_actions", [])
        audit = data.get("recent_audit", [])
        lines = [f"Protection mode: {data['mode']}."]
        if actions:
            lines.append("Recent response actions:")
            for act in actions[:5]:
                lines.append(f"- [{act['action_id']}] {act['status'].upper()} {act['action_type']} target={act['target']}")
        else:
            lines.append("No response actions recorded.")
        if audit:
            lines.append(f"Latest audit entry: [{audit[0].get('event_type')}] {audit[0].get('summary')}")
        return "\n".join(lines)

    def _answer_summary(self, data: dict[str, Any]) -> tuple[str, list[ActionProposal]]:
        snap = data.get("latest_snapshot") or {}
        incidents = data.get("incidents", [])
        proposals = self._extract_proposals(incidents)
        res = (
            f"CPU {snap.get('cpu_pct', 'N/A')}%, RAM {snap.get('ram_pct', 'N/A')}%, GPU {snap.get('gpu_util_pct', 'N/A')}%"
            if snap
            else "no snapshots yet"
        )
        text = (
            f"Aurora status: mode={data['mode']}, workload={data['workload']} ({data['behavioral_status']}), "
            f"ML={data.get('ml_status', {}).get('state', 'baseline-only')}, Aurora RSS={data['aurora_rss_mb']} MB.\n"
            f"Telemetry: {res}. Open/recent incidents: {len(incidents)}, alerts: {len(data.get('recent_alerts', []))}."
        )
        return text, proposals
