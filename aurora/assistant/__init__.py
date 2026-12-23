"""Aurora on-demand, GPU-only, policy-governed conversational assistant."""

from aurora.assistant.context import (
    GENERAL_SYSTEM_PROMPT,
    SafeContextBuilder,
    needs_host_telemetry,
    sanitize_untrusted_text,
)
from aurora.assistant.grounded import AssistantReply, GroundedAssistant
from aurora.assistant.installer import LLMInstaller, LLMInstallStatus, LLMIntegrityError
from aurora.assistant.policy import (
    ActionProposal,
    AssistantGovernor,
    AssistantPolicy,
    GovernorDecision,
)
from aurora.assistant.service import AssistantService
from aurora.assistant.worker import LLMContextOverflowError, LlamaWorkerManager, WorkerTelemetry

__all__ = [
    "ActionProposal",
    "AssistantGovernor",
    "AssistantPolicy",
    "AssistantReply",
    "AssistantService",
    "GENERAL_SYSTEM_PROMPT",
    "GovernorDecision",
    "GroundedAssistant",
    "LLMContextOverflowError",
    "LLMInstallStatus",
    "LLMInstaller",
    "LLMIntegrityError",
    "LlamaWorkerManager",
    "SafeContextBuilder",
    "WorkerTelemetry",
    "needs_host_telemetry",
    "sanitize_untrusted_text",
]
