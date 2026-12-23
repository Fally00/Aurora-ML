"""Hardware, workload, and action-proposal barriers for Aurora's assistant."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Optional

from config import ASSISTANT_POLICY_PATH, AURORA_RSS_BUDGET_MB

LOGGER = logging.getLogger(__name__)


@dataclass
class AssistantPolicy:
    """User-controllable resource and safety barriers for the local LLM worker."""

    enabled: bool = True
    gpu_only: bool = True
    min_free_vram_mb: float = 3000.0
    blocked_workloads: tuple[str, ...] = ("gaming",)
    idle_unload_seconds: int = 300
    max_context_tokens: int = 3072
    max_response_tokens: int = 384
    aurora_rss_budget_mb: float = AURORA_RSS_BUDGET_MB
    model_filename: str = "Aurora-4B-Defender-Q4_K_M.gguf"
    allow_action_proposals: bool = True

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["blocked_workloads"] = list(self.blocked_workloads)
        return data

    def save(self, path: str | Path = ASSISTANT_POLICY_PATH) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, target)

    @classmethod
    def load(cls, path: str | Path = ASSISTANT_POLICY_PATH) -> "AssistantPolicy":
        target = Path(path)
        if not target.exists():
            return cls()
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            blocked = tuple(str(w).strip().lower() for w in raw.get("blocked_workloads", ("gaming",)))
            return cls(
                enabled=bool(raw.get("enabled", True)),
                gpu_only=bool(raw.get("gpu_only", True)),
                min_free_vram_mb=max(512.0, float(raw.get("min_free_vram_mb", 3000.0))),
                blocked_workloads=blocked,
                idle_unload_seconds=max(0, int(raw.get("idle_unload_seconds", 300))),
                max_context_tokens=min(8192, max(512, int(raw.get("max_context_tokens", 3072)))),
                max_response_tokens=min(1024, max(64, int(raw.get("max_response_tokens", 384)))),
                aurora_rss_budget_mb=max(100.0, float(raw.get("aurora_rss_budget_mb", AURORA_RSS_BUDGET_MB))),
                model_filename=str(raw.get("model_filename", "Aurora-4B-Defender-Q4_K_M.gguf")),
                allow_action_proposals=bool(raw.get("allow_action_proposals", True)),
            )
        except (OSError, ValueError, TypeError) as exc:
            LOGGER.warning("Could not load assistant policy %s; using defaults: %s", target, exc)
            return cls()


@dataclass(frozen=True, slots=True)
class GovernorDecision:
    """Result of checking whether the GPU LLM worker is permitted to run."""

    allowed: bool
    backend: Literal["gpu", "grounded"]
    reason: str
    free_vram_mb: Optional[float] = None


@dataclass(slots=True)
class ActionProposal:
    """Structured reversible containment action proposed by the assistant."""

    incident_id: str
    action_type: str  # quarantine_file | suspend_process | block_endpoint
    target: dict[str, Any]
    summary: str
    reason: str
    action_id: Optional[str] = None
    policy_status: str = "pending"  # pending | denied | abstained
    policy_reason: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "incident_id": self.incident_id,
            "action_type": self.action_type,
            "target": dict(self.target),
            "summary": self.summary,
            "reason": self.reason,
            "action_id": self.action_id,
            "policy_status": self.policy_status,
            "policy_reason": self.policy_reason,
            "details": dict(self.details),
        }


class AssistantGovernor:
    """Enforces GPU-only, VRAM, and workload barriers before loading or keeping the LLM."""

    def __init__(self, policy: Optional[AssistantPolicy] = None) -> None:
        self.policy = policy or AssistantPolicy()

    def evaluate(
        self,
        *,
        workload: str,
        free_vram_mb: Optional[float],
        worker_installed: bool = True,
        worker_already_running: bool = False,
    ) -> GovernorDecision:
        """Decide whether GPU LLM inference is allowed or must fall back to grounded mode."""
        if not self.policy.enabled:
            return GovernorDecision(False, "grounded", "Assistant LLM disabled by policy.", free_vram_mb)

        wl = (workload or "unknown").strip().lower()
        if wl in self.policy.blocked_workloads:
            return GovernorDecision(
                False,
                "grounded",
                f"Blocked during '{wl}' workload to protect GPU VRAM/performance.",
                free_vram_mb,
            )

        if not worker_installed:
            return GovernorDecision(
                False,
                "grounded",
                "Local GPU runtime/model not installed (run: aurora llm install).",
                free_vram_mb,
            )

        if self.policy.gpu_only and free_vram_mb is None:
            return GovernorDecision(
                False,
                "grounded",
                "GPU-only policy active and no dedicated NVIDIA GPU detected.",
                None,
            )

        # When worker is already running, its ~2.2 GB VRAM is already allocated; only
        # enforce a safety floor of 512 MB remaining so desktop rendering stays smooth.
        required_vram = 512.0 if worker_already_running else self.policy.min_free_vram_mb
        if free_vram_mb is not None and free_vram_mb < required_vram:
            return GovernorDecision(
                False,
                "grounded",
                f"Insufficient free VRAM ({free_vram_mb:.0f} MB < {required_vram:.0f} MB required).",
                free_vram_mb,
            )

        return GovernorDecision(True, "gpu", "GPU and workload barriers satisfied.", free_vram_mb)
