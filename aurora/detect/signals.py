"""Common evidence-bearing detection signal shared across all Aurora detectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal, Optional
from uuid import uuid4

SignalSource = Literal[
    "ml_anomaly",
    "baseline_deviation",
    "process_behavior",
    "network_behavior",
    "temporal",
    "file_monitor",
    "event_log",
]

SeverityLevel = Literal["info", "warning", "critical"]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


@dataclass(slots=True)
class DetectionSignal:
    """Single traceable detection finding emitted by any Aurora detector."""

    source: SignalSource
    rule_id: str
    title: str
    description: str
    severity: SeverityLevel
    confidence: float  # Calibrated evidence weight in [0.0, 1.0]
    workload: str = "unknown"
    pid: Optional[int] = None
    process_name: Optional[str] = None
    exe_path: Optional[str] = None
    file_path: Optional[str] = None
    remote_endpoint: Optional[str] = None
    event_id: Optional[int] = None
    model_version: Optional[str] = None
    duration_seconds: float = 0.0
    evidence: dict[str, Any] = field(default_factory=dict)
    signal_id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=_utc_now)

    def __post_init__(self) -> None:
        self.confidence = min(max(float(self.confidence), 0.0), 1.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "signal_id": self.signal_id,
            "timestamp": self.timestamp,
            "source": self.source,
            "rule_id": self.rule_id,
            "title": self.title,
            "description": self.description,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "workload": self.workload,
            "pid": self.pid,
            "process_name": self.process_name,
            "exe_path": self.exe_path,
            "file_path": self.file_path,
            "remote_endpoint": self.remote_endpoint,
            "event_id": self.event_id,
            "model_version": self.model_version,
            "duration_seconds": round(self.duration_seconds, 2),
            "evidence": dict(self.evidence),
        }
