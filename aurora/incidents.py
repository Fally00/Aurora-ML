"""Incident correlation engine, evidence snapshots, persistence, and explainability."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence
from uuid import uuid4

from Core.alerts import Alert
from Data.storage import MetricsDB
from aurora.detect.signals import DetectionSignal, SeverityLevel

LOGGER = logging.getLogger(__name__)

INCIDENT_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS incidents (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('info', 'warning', 'critical')),
    confidence REAL NOT NULL,
    title TEXT NOT NULL,
    workload_context_json TEXT NOT NULL,
    process_info_json TEXT NOT NULL,
    related_files_json TEXT NOT NULL,
    related_network_json TEXT NOT NULL,
    event_log_evidence_json TEXT NOT NULL,
    detection_rules_json TEXT NOT NULL,
    model_versions_json TEXT NOT NULL,
    sources_json TEXT NOT NULL,
    timeline_json TEXT NOT NULL,
    explanation TEXT NOT NULL,
    recommended_response_json TEXT NOT NULL,
    response_status TEXT NOT NULL DEFAULT 'none',
    evidence_snapshot_json TEXT NOT NULL,
    duration_seconds REAL NOT NULL DEFAULT 0.0,
    signal_count INTEGER NOT NULL DEFAULT 1,
    dedupe_key TEXT,
    last_seen_epoch REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_incidents_updated ON incidents(updated_at);
CREATE INDEX IF NOT EXISTS idx_incidents_severity ON incidents(severity, response_status);
CREATE INDEX IF NOT EXISTS idx_incidents_dedupe ON incidents(dedupe_key, last_seen_epoch);
"""

STATISTICAL_ONLY_SOURCES = frozenset({
    "ml_anomaly",
    "baseline_deviation",
    "temporal",
    "assistant_proposal",
    "operator_manual",
})
_STATISTICAL_ONLY_SOURCES = STATISTICAL_ONLY_SOURCES


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _norm_path(path: Optional[str]) -> str:
    if not path:
        return ""
    return os.path.normcase(os.path.abspath(path)).lower()


@dataclass
class Incident:
    """Correlated, explainable security incident backed by immutable evidence."""

    title: str
    severity: SeverityLevel
    confidence: float
    workload_context: dict[str, Any] = field(default_factory=dict)
    process_info: dict[str, Any] = field(default_factory=dict)
    related_files: list[str] = field(default_factory=list)
    related_network: list[str] = field(default_factory=list)
    event_log_evidence: list[dict[str, Any]] = field(default_factory=list)
    detection_rules: list[str] = field(default_factory=list)
    model_versions: list[str] = field(default_factory=list)
    sources: list[str] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    explanation: str = ""
    recommended_response: dict[str, Any] = field(default_factory=lambda: {"action_type": "none"})
    response_status: str = "none"
    evidence_snapshot: dict[str, Any] = field(default_factory=dict)
    duration_seconds: float = 0.0
    signal_count: int = 1
    dedupe_key: Optional[str] = None
    last_seen_epoch: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: str(uuid4()))
    timestamp: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)

    def non_statistical_sources(self) -> list[str]:
        """Return deduplicated independent concrete telemetry sources (excluding ML/temporal/proposals)."""
        seen: set[str] = set()
        result: list[str] = []
        for src in self.sources:
            if src not in STATISTICAL_ONLY_SOURCES and src not in seen:
                seen.add(src)
                result.append(src)
        return result

    def has_non_ml_corroboration(self) -> bool:
        """Return True iff at least one concrete host/OS/process/file/network/log signal backs this incident."""
        return bool(self.non_statistical_sources())

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "updated_at": self.updated_at,
            "severity": self.severity,
            "confidence": round(self.confidence, 3),
            "title": self.title,
            "workload_context": dict(self.workload_context),
            "process_info": dict(self.process_info),
            "related_files": list(self.related_files),
            "related_network": list(self.related_network),
            "event_log_evidence": list(self.event_log_evidence),
            "detection_rules": list(self.detection_rules),
            "model_versions": list(self.model_versions),
            "sources": list(self.sources),
            "timeline": list(self.timeline),
            "explanation": self.explanation,
            "recommended_response": dict(self.recommended_response),
            "response_status": self.response_status,
            "evidence_snapshot": dict(self.evidence_snapshot),
            "duration_seconds": round(self.duration_seconds, 2),
            "signal_count": self.signal_count,
            "dedupe_key": self.dedupe_key,
        }


def compute_evidence_confidence(signals: Sequence[DetectionSignal]) -> float:
    """Noisy-OR evidence combination across independent signal sources.

    Methodology:
    1. Group signals by independent ``source`` and take the highest calibrated
       confidence within each source (prevents the same detector spamming the score).
    2. Combine independent sources via noisy-OR: ``1 - prod(1 - p_source)``.
    3. Safety cap: if *only* statistical/ML sources are present (no concrete
       process, file, network, or event-log corroboration), cap confidence at
       0.65 so an ML score alone can never cross autonomous remediation thresholds.
    """
    if not signals:
        return 0.0
    max_by_source: dict[str, float] = {}
    for sig in signals:
        prev = max_by_source.get(sig.source, 0.0)
        if sig.confidence > prev:
            max_by_source[sig.source] = sig.confidence

    complement = 1.0
    for weight in max_by_source.values():
        complement *= 1.0 - min(max(weight, 0.0), 0.99)
    combined = 1.0 - complement

    if set(max_by_source).issubset(_STATISTICAL_ONLY_SOURCES):
        combined = min(combined, 0.65)
    return round(min(max(combined, 0.0), 0.99), 4)


def recommend_response(incident: Incident) -> dict[str, Any]:
    """Recommend a safe, reversible action (or abstain) based on concrete evidence."""
    # Never recommend active remediation on ML/statistical scores alone.
    if not incident.has_non_ml_corroboration():
        return {
            "action_type": "none",
            "target": None,
            "reason": "Statistical/ML deviation only; inspect before taking host action.",
        }

    if incident.confidence < 0.65:
        return {
            "action_type": "none",
            "target": None,
            "reason": f"Confidence ({incident.confidence:.2f}) below action recommendation threshold.",
        }

    pid = incident.process_info.get("pid")
    proc_name = incident.process_info.get("name")
    if pid and proc_name and incident.confidence >= 0.78:
        return {
            "action_type": "suspend_process",
            "target": {
                "pid": int(pid),
                "name": str(proc_name),
                "exe_path": incident.process_info.get("exe_path", ""),
                "create_time": incident.process_info.get("create_time"),
                "exe_sha256": incident.process_info.get("exe_sha256"),
            },
            "reason": (
                f"Corroborated suspicious process {proc_name} (PID {pid}) across "
                f"{len(incident.sources)} evidence sources (confidence {incident.confidence:.2f})."
            ),
        }

    if incident.related_files and incident.confidence >= 0.72:
        return {
            "action_type": "quarantine_file",
            "target": {"path": incident.related_files[0]},
            "reason": f"Suspicious executable/file activity at {incident.related_files[0]}.",
        }

    if incident.related_network and incident.confidence >= 0.72:
        endpoint = incident.related_network[0]
        remote_ip = endpoint.rsplit(":", 1)[0]
        return {
            "action_type": "block_endpoint",
            "target": {"remote_ip": remote_ip, "endpoint": endpoint},
            "reason": f"Suspicious outbound network endpoint {endpoint}.",
        }

    return {
        "action_type": "none",
        "target": None,
        "reason": "Monitor and review evidence; no automatic containment action needed.",
    }


def build_explanation(incident: Incident) -> str:
    """Produce a clear, auditable plain-language explanation of the incident."""
    wl = incident.workload_context.get("label", "unknown")
    wl_conf = incident.workload_context.get("confidence")
    wl_str = f"{wl} (conf {wl_conf:.2f})" if isinstance(wl_conf, (int, float)) else str(wl)

    proc_name = incident.process_info.get("name")
    pid = incident.process_info.get("pid")
    proc_str = f"{proc_name} (PID {pid})" if proc_name and pid else (proc_name or "no single process")

    baselines = incident.workload_context.get("violated_metrics") or []
    baseline_str = "; ".join(baselines[:2]) if baselines else "no workload resource baseline violated"

    rec = incident.recommended_response
    rec_type = rec.get("action_type", "none")
    rec_str = f"{rec_type} ({rec.get('reason', '')})" if rec_type != "none" else "observe/inspect only"

    return (
        f"What happened: {incident.title}. "
        f"Process: {proc_str}. "
        f"Active workload: {wl_str}. "
        f"Baseline check: {baseline_str}. "
        f"Contributing sources ({len(incident.sources)}): {', '.join(incident.sources)} "
        f"[rules: {', '.join(incident.detection_rules[:5])}]. "
        f"Persistence: {incident.duration_seconds:.0f}s ({incident.signal_count} signals, "
        f"confidence {incident.confidence:.2f}). "
        f"Recommended action: {rec_str}."
    )


class IncidentManager:
    """Correlates multi-source signals into deduplicated, persistent incidents."""

    def __init__(
        self,
        storage: MetricsDB,
        *,
        correlation_window_seconds: float = 180.0,
        mirror_to_alerts: bool = True,
    ) -> None:
        self._storage = storage
        self._window = correlation_window_seconds
        self._mirror_to_alerts = mirror_to_alerts
        self._lock = threading.Lock()
        # Keep in-memory index of recent open incidents for O(1) multi-source correlation.
        self._active_incidents: dict[str, Incident] = {}
        self._active_signals: dict[str, list[DetectionSignal]] = {}
        self._init_schema()

    def _init_schema(self) -> None:
        conn = self._storage.connection()
        conn.executescript(INCIDENT_SCHEMA_SQL)
        conn.execute(
            "INSERT OR IGNORE INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
            (4, _utc_now(), "Aurora incident intelligence schema"),
        )
        conn.commit()

    def ingest_signals(
        self,
        signals: Sequence[DetectionSignal],
        *,
        workload_context: Optional[Mapping[str, Any]] = None,
        evidence_snapshot: Optional[Mapping[str, Any]] = None,
        now_epoch: Optional[float] = None,
    ) -> list[Incident]:
        """Correlate incoming signals into new or updated incidents and persist them."""
        if not signals:
            return []
        now = time.time() if now_epoch is None else now_epoch
        touched: dict[str, Incident] = {}

        with self._lock:
            self._prune_expired_cache(now)
            for sig in signals:
                incident = self._find_correlated_incident(sig, now)
                if incident is None:
                    incident = self._create_incident(
                        sig,
                        workload_context=workload_context or {"label": sig.workload},
                        evidence_snapshot=evidence_snapshot or {},
                        now=now,
                    )
                    self._active_incidents[incident.id] = incident
                    self._active_signals[incident.id] = [sig]
                else:
                    self._merge_signal(
                        incident,
                        sig,
                        workload_context=workload_context,
                        evidence_snapshot=evidence_snapshot,
                        now=now,
                    )
                touched[incident.id] = incident

            result = list(touched.values())
            for inc in result:
                self._persist(inc)
                if self._mirror_to_alerts and inc.severity in {"warning", "critical"}:
                    self._mirror_alert(inc)
        return result

    def _prune_expired_cache(self, now: float) -> None:
        expired = [
            inc_id
            for inc_id, inc in self._active_incidents.items()
            if (now - inc.last_seen_epoch) > self._window
            or inc.response_status in {"dismissed", "marked_normal"}
        ]
        for inc_id in expired:
            self._active_incidents.pop(inc_id, None)
            self._active_signals.pop(inc_id, None)

    def _find_correlated_incident(self, sig: DetectionSignal, now: float) -> Optional[Incident]:
        sig_file = _norm_path(sig.file_path)
        sig_exe = _norm_path(sig.exe_path)
        for inc in self._active_incidents.values():
            if (now - inc.last_seen_epoch) > self._window:
                continue
            # Match by PID
            if sig.pid is not None and inc.process_info.get("pid") == sig.pid:
                return inc
            # Match by executable/file path (e.g., file drop -> execution of same binary)
            inc_paths = {_norm_path(p) for p in inc.related_files}
            if inc.process_info.get("exe_path"):
                inc_paths.add(_norm_path(inc.process_info["exe_path"]))
            inc_paths.discard("")
            if (sig_file and sig_file in inc_paths) or (sig_exe and sig_exe in inc_paths):
                return inc
            # Match by remote endpoint
            if sig.remote_endpoint and sig.remote_endpoint in inc.related_network:
                return inc
            # Match by exact dedupe key (e.g., repeated ML/baseline anomaly in same workload)
            if inc.dedupe_key and inc.dedupe_key == self._signal_dedupe_key(sig):
                return inc
        return None

    @staticmethod
    def _signal_dedupe_key(sig: DetectionSignal) -> str:
        if sig.pid is not None:
            return f"pid:{sig.pid}:{sig.process_name or ''}"
        if sig.file_path:
            return f"file:{_norm_path(sig.file_path)}"
        if sig.remote_endpoint:
            return f"net:{sig.remote_endpoint}"
        if sig.event_id is not None:
            return f"evt:{sig.event_id}"
        return f"rule:{sig.rule_id}:{sig.workload}"

    def _create_incident(
        self,
        sig: DetectionSignal,
        *,
        workload_context: Mapping[str, Any],
        evidence_snapshot: Mapping[str, Any],
        now: float,
    ) -> Incident:
        proc_info: dict[str, Any] = {}
        if sig.pid is not None or sig.process_name:
            proc_info = {
                "pid": sig.pid,
                "name": sig.process_name or "unknown",
                "exe_path": sig.exe_path or "",
                "create_time": sig.evidence.get("create_time"),
                "parent_name": sig.evidence.get("parent_name", ""),
                "ancestry": sig.evidence.get("ancestry", []),
                "exe_sha256": sig.evidence.get("exe_sha256"),
                "cmdline_summary": sig.evidence.get("cmdline_summary", ""),
            }
        related_files = [sig.file_path] if sig.file_path else []
        related_net = [sig.remote_endpoint] if sig.remote_endpoint else []
        event_logs = (
            [{"event_id": sig.event_id, "title": sig.title, "evidence": sig.evidence}]
            if sig.event_id is not None
            else []
        )
        inc = Incident(
            title=sig.title,
            severity=sig.severity,
            confidence=compute_evidence_confidence([sig]),
            workload_context=dict(workload_context),
            process_info=proc_info,
            related_files=related_files,
            related_network=related_net,
            event_log_evidence=event_logs,
            detection_rules=[sig.rule_id],
            model_versions=[sig.model_version] if sig.model_version else [],
            sources=[sig.source],
            timeline=[
                {
                    "timestamp": sig.timestamp,
                    "source": sig.source,
                    "rule_id": sig.rule_id,
                    "title": sig.title,
                    "confidence": round(sig.confidence, 3),
                }
            ],
            evidence_snapshot=dict(evidence_snapshot),
            duration_seconds=max(0.0, sig.duration_seconds),
            signal_count=1,
            dedupe_key=self._signal_dedupe_key(sig),
            last_seen_epoch=now,
        )
        inc.recommended_response = recommend_response(inc)
        if inc.recommended_response.get("action_type") != "none":
            inc.response_status = "recommended"
        inc.explanation = build_explanation(inc)
        return inc

    def _merge_signal(
        self,
        inc: Incident,
        sig: DetectionSignal,
        *,
        workload_context: Optional[Mapping[str, Any]],
        evidence_snapshot: Optional[Mapping[str, Any]],
        now: float,
    ) -> None:
        sigs = self._active_signals.setdefault(inc.id, [])
        sigs.append(sig)
        inc.signal_count += 1
        inc.updated_at = _utc_now()
        elapsed = max(0.0, now - (inc.last_seen_epoch - inc.duration_seconds))
        inc.duration_seconds = max(inc.duration_seconds, sig.duration_seconds, elapsed)
        inc.last_seen_epoch = now

        if sig.source not in inc.sources:
            inc.sources.append(sig.source)
        if sig.rule_id not in inc.detection_rules:
            inc.detection_rules.append(sig.rule_id)
        if sig.model_version and sig.model_version not in inc.model_versions:
            inc.model_versions.append(sig.model_version)
        if sig.file_path and sig.file_path not in inc.related_files:
            inc.related_files.append(sig.file_path)
        if sig.remote_endpoint and sig.remote_endpoint not in inc.related_network:
            inc.related_network.append(sig.remote_endpoint)
        if sig.event_id is not None:
            inc.event_log_evidence.append(
                {"event_id": sig.event_id, "title": sig.title, "evidence": sig.evidence}
            )
        if not inc.process_info and (sig.pid is not None or sig.process_name):
            inc.process_info = {
                "pid": sig.pid,
                "name": sig.process_name or "unknown",
                "exe_path": sig.exe_path or "",
                "parent_name": sig.evidence.get("parent_name", ""),
                "ancestry": sig.evidence.get("ancestry", []),
                "exe_sha256": sig.evidence.get("exe_sha256"),
            }
        elif inc.process_info and sig.exe_path and not inc.process_info.get("exe_path"):
            inc.process_info["exe_path"] = sig.exe_path

        if workload_context:
            inc.workload_context.update(workload_context)
        if evidence_snapshot and not inc.evidence_snapshot:
            inc.evidence_snapshot = dict(evidence_snapshot)

        if len(inc.timeline) < 64:
            inc.timeline.append(
                {
                    "timestamp": sig.timestamp,
                    "source": sig.source,
                    "rule_id": sig.rule_id,
                    "title": sig.title,
                    "confidence": round(sig.confidence, 3),
                }
            )

        inc.confidence = compute_evidence_confidence(sigs)

        # Escalate severity when multiple independent sources corroborate or critical signal arrives.
        if sig.severity == "critical" or (len(inc.sources) >= 3 and inc.confidence >= 0.85):
            inc.severity = "critical"
        elif sig.severity == "warning" and inc.severity == "info":
            inc.severity = "warning"

        # Update title when multi-source correlation forms a richer incident.
        if len(inc.sources) >= 2:
            proc_label = inc.process_info.get("name") or (
                os.path.basename(inc.related_files[0]) if inc.related_files else "host activity"
            )
            inc.title = f"Correlated {inc.severity} incident on {proc_label} ({len(inc.sources)} sources)"

        inc.recommended_response = recommend_response(inc)
        if inc.response_status == "none" and inc.recommended_response.get("action_type") != "none":
            inc.response_status = "recommended"
        inc.explanation = build_explanation(inc)

    def _persist(self, inc: Incident) -> None:
        conn = self._storage.connection()
        conn.execute(
            """INSERT INTO incidents (
                   id, timestamp, updated_at, severity, confidence, title,
                   workload_context_json, process_info_json, related_files_json,
                   related_network_json, event_log_evidence_json, detection_rules_json,
                   model_versions_json, sources_json, timeline_json, explanation,
                   recommended_response_json, response_status, evidence_snapshot_json,
                   duration_seconds, signal_count, dedupe_key, last_seen_epoch
               ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT(id) DO UPDATE SET
                   updated_at=excluded.updated_at,
                   severity=excluded.severity,
                   confidence=excluded.confidence,
                   title=excluded.title,
                   workload_context_json=excluded.workload_context_json,
                   process_info_json=excluded.process_info_json,
                   related_files_json=excluded.related_files_json,
                   related_network_json=excluded.related_network_json,
                   event_log_evidence_json=excluded.event_log_evidence_json,
                   detection_rules_json=excluded.detection_rules_json,
                   model_versions_json=excluded.model_versions_json,
                   sources_json=excluded.sources_json,
                   timeline_json=excluded.timeline_json,
                   explanation=excluded.explanation,
                   recommended_response_json=excluded.recommended_response_json,
                   response_status=excluded.response_status,
                   evidence_snapshot_json=excluded.evidence_snapshot_json,
                   duration_seconds=excluded.duration_seconds,
                   signal_count=excluded.signal_count,
                   last_seen_epoch=excluded.last_seen_epoch
            """,
            (
                inc.id,
                inc.timestamp,
                inc.updated_at,
                inc.severity,
                inc.confidence,
                inc.title,
                json.dumps(inc.workload_context, ensure_ascii=False),
                json.dumps(inc.process_info, ensure_ascii=False),
                json.dumps(inc.related_files, ensure_ascii=False),
                json.dumps(inc.related_network, ensure_ascii=False),
                json.dumps(inc.event_log_evidence, ensure_ascii=False),
                json.dumps(inc.detection_rules, ensure_ascii=False),
                json.dumps(inc.model_versions, ensure_ascii=False),
                json.dumps(inc.sources, ensure_ascii=False),
                json.dumps(inc.timeline, ensure_ascii=False),
                inc.explanation,
                json.dumps(inc.recommended_response, ensure_ascii=False),
                inc.response_status,
                json.dumps(inc.evidence_snapshot, ensure_ascii=False),
                inc.duration_seconds,
                inc.signal_count,
                inc.dedupe_key,
                inc.last_seen_epoch,
            ),
        )
        conn.commit()

    def _mirror_alert(self, inc: Incident) -> None:
        self._storage.record_alert(
            Alert(
                module="aurora_defender",
                severity=inc.severity,
                title=inc.title,
                signals={
                    "incident_id": inc.id,
                    "confidence": round(inc.confidence, 3),
                    "sources": inc.sources,
                    "explanation": inc.explanation,
                },
                grouped_count=inc.signal_count,
            ),
            dedupe_key=f"incident:{inc.id}",
            cooldown_seconds=self._window,
        )

    def get_incidents(self, limit: int = 100, *, include_closed: bool = True) -> list[Incident]:
        if limit <= 0:
            return []
        conn = self._storage.connection()
        if include_closed:
            rows = conn.execute(
                "SELECT * FROM incidents ORDER BY updated_at DESC LIMIT ?", (limit,)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE response_status NOT IN ('dismissed', 'marked_normal') "
                "ORDER BY updated_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_incident(row) for row in rows]

    def get_incident(self, incident_id: str) -> Optional[Incident]:
        row = self._storage.connection().execute(
            "SELECT * FROM incidents WHERE id = ?", (incident_id,)
        ).fetchone()
        return self._row_to_incident(row) if row is not None else None

    def update_response_status(self, incident_id: str, status: str) -> bool:
        with self._lock:
            now_iso = _utc_now()
            cursor = self._storage.connection().execute(
                "UPDATE incidents SET response_status = ?, updated_at = ? WHERE id = ?",
                (status, now_iso, incident_id),
            )
            self._storage.connection().commit()
            if incident_id in self._active_incidents:
                self._active_incidents[incident_id].response_status = status
                self._active_incidents[incident_id].updated_at = now_iso
            return cursor.rowcount > 0

    def count_incidents(self) -> int:
        row = self._storage.connection().execute("SELECT COUNT(*) FROM incidents").fetchone()
        return int(row[0]) if row else 0

    @staticmethod
    def _row_to_incident(row: Any) -> Incident:
        return Incident(
            id=row["id"],
            timestamp=row["timestamp"],
            updated_at=row["updated_at"],
            severity=row["severity"],
            confidence=float(row["confidence"]),
            title=row["title"],
            workload_context=json.loads(row["workload_context_json"]),
            process_info=json.loads(row["process_info_json"]),
            related_files=json.loads(row["related_files_json"]),
            related_network=json.loads(row["related_network_json"]),
            event_log_evidence=json.loads(row["event_log_evidence_json"]),
            detection_rules=json.loads(row["detection_rules_json"]),
            model_versions=json.loads(row["model_versions_json"]),
            sources=json.loads(row["sources_json"]),
            timeline=json.loads(row["timeline_json"]),
            explanation=row["explanation"],
            recommended_response=json.loads(row["recommended_response_json"]),
            response_status=row["response_status"],
            evidence_snapshot=json.loads(row["evidence_snapshot_json"]),
            duration_seconds=float(row["duration_seconds"]),
            signal_count=int(row["signal_count"]),
            dedupe_key=row["dedupe_key"],
            last_seen_epoch=float(row["last_seen_epoch"]),
        )
