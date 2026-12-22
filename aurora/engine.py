"""Central autonomous defense engine orchestrating telemetry, ML, incidents, and response."""

from __future__ import annotations

import json
import logging
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from Core.alerts import Alert
from Core.schema_v2 import SystemSnapshotV2
from Data.storage import MetricsDB
from aurora.detect.ml_detector import MLDetectionEngine, MLTickResult
from aurora.detect.network_analyzer import NetworkBehaviorAnalyzer
from aurora.detect.process_analyzer import ProcessBehaviorAnalyzer
from aurora.detect.signals import DetectionSignal
from aurora.health import ComponentHealth, HealthTracker, get_health_registry
from aurora.incidents import Incident, IncidentManager
from aurora.ml.features import extract_feature_vector
from aurora.ml.registry import ModelRegistry
from aurora.response.engine import ResponseEngine
from aurora.response.policy import OperatingMode
from aurora.telemetry.network_tracker import ConnectionRecord, NetworkEvent, NetworkTracker
from aurora.telemetry.process_tracker import ProcessLifecycleEvent, ProcessRecord, ProcessTracker
from aurora.workload.classifier import WorkloadAssessment, WorkloadEngine
from aurora.workload.profiles import WorkloadProfileStore
from config import (
    AUDIT_LOG_PATH,
    AUTONOMY_CONFIG_PATH,
    EMERGENCY_DISABLE_FILE,
    MODELS_DIR,
    PROFILES_PATH,
    QUARANTINE_DIR,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class DefenseStateSnapshot:
    """Thread-safe summary exposed to the Textual UI and CLI status commands."""

    mode: OperatingMode
    emergency_disabled: bool
    workload: str
    workload_confidence: float
    workload_source: str
    behavioral_status: str  # "normal" | "elevated" | "anomalous" | "learning"
    ml_status: dict[str, Any] = field(default_factory=dict)
    baseline_summary: dict[str, Any] = field(default_factory=dict)
    health_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    overall_health: str = "starting"
    queue_depth: int = 0
    dropped_events: int = 0
    latest_inference_ms: float = 0.0
    latest_combined_score: float = 0.0
    active_processes_count: int = 0
    external_connections_count: int = 0
    recent_transitions: list[dict[str, Any]] = field(default_factory=list)


def alert_to_signal(alert: Alert, *, workload: str) -> Optional[DetectionSignal]:
    """Convert a Module B file or Event Log alert into a correlatable DetectionSignal."""
    if alert.module == "aurora_defender":
        return None  # Do not re-ingest our own mirrored alerts
    sig_data = dict(alert.signals or {})
    if "channel" in sig_data and "event_id" in sig_data:
        event_id = int(sig_data["event_id"])
        return DetectionSignal(
            source="event_log",
            rule_id=f"eventlog_{sig_data['channel'].lower()}_{event_id}",
            title=alert.title,
            description=f"Windows Event Log {sig_data['channel']} Event ID {event_id}: {alert.title}",
            severity=alert.severity,
            confidence=0.92 if alert.severity == "critical" else 0.70,
            workload=workload,
            event_id=event_id,
            evidence=sig_data,
        )

    file_path = sig_data.get("path")
    is_exec = bool(sig_data.get("executable"))
    is_startup = bool(sig_data.get("startup_path"))
    is_critical = bool(sig_data.get("critical_path"))
    is_delete_burst = bool(sig_data.get("delete_burst"))
    # Only security-relevant file events (executables, startup/critical paths, or mass deletion
    # bursts) escalate into security Incidents; ordinary single document edits stay passive alerts.
    if not (is_exec or is_startup or is_critical or is_delete_burst):
        return None

    conf = 0.72 if (is_startup or is_critical) else (0.68 if is_delete_burst else 0.62)
    return DetectionSignal(
        source="file_monitor",
        rule_id=(
            "file_startup_or_critical"
            if (is_startup or is_critical)
            else ("file_mass_deletion_burst" if is_delete_burst else "file_executable_change")
        ),
        title=alert.title,
        description=f"File monitor event on {file_path or 'watched path'} during {workload}.",
        severity=alert.severity,
        confidence=conf,
        workload=workload,
        file_path=str(file_path) if file_path else None,
        evidence=sig_data,
    )


class DefenseEngine:
    """Async, bounded-queue coordinator for workload-aware ML detection and response."""

    def __init__(
        self,
        storage: MetricsDB,
        *,
        mode: OperatingMode = "OBSERVE",
        models_dir: str | Path = MODELS_DIR,
        profiles_path: str | Path = PROFILES_PATH,
        quarantine_dir: str | Path = QUARANTINE_DIR,
        audit_log_path: str | Path = AUDIT_LOG_PATH,
        mode_config_path: str | Path = AUTONOMY_CONFIG_PATH,
        emergency_disable_path: str | Path = EMERGENCY_DISABLE_FILE,
        process_tracker: Optional[ProcessTracker] = None,
        network_tracker: Optional[NetworkTracker] = None,
        queue_maxsize: int = 256,
        poll_subsystems_every_n_ticks: int = 3,
    ) -> None:
        self.storage = storage
        self.registry = ModelRegistry(models_dir)
        self.profiles = WorkloadProfileStore(profiles_path)
        self.ml = MLDetectionEngine(registry=self.registry, profiles=self.profiles)
        self.workload_engine = WorkloadEngine(ml_model=self.ml.workload_model)
        self.process_tracker = process_tracker or ProcessTracker()
        self.network_tracker = network_tracker or NetworkTracker()
        self.process_analyzer = ProcessBehaviorAnalyzer()
        self.network_analyzer = NetworkBehaviorAnalyzer()
        self.incidents = IncidentManager(storage)
        self.response = ResponseEngine(
            storage=storage,
            incidents=self.incidents,
            mode=mode,
            mode_config_path=mode_config_path,
            emergency_disable_path=emergency_disable_path,
            quarantine_dir=quarantine_dir,
            audit_log_path=audit_log_path,
        )

        self._poll_every = max(1, poll_subsystems_every_n_ticks)
        # Priority-aware bounded queues + durable SQLite spillover for Priority 1 alerts
        # and fair burst scheduling so continuous alert storms cannot starve snapshots.
        self._alert_queue: queue.Queue[Alert] = queue.Queue(maxsize=max(64, queue_maxsize))
        self._snapshot_queue: queue.Queue[SystemSnapshotV2] = queue.Queue(maxsize=max(16, queue_maxsize))
        self._max_alert_burst = 8
        self._consecutive_alerts = 0
        self._prefer_spilled_alert = False
        self._spillover_lock = threading.Lock()
        self._spilled_security_events = 0
        self._corrupt_spillover_events = 0
        self._queue_cond = threading.Condition()
        self._lifecycle_lock = threading.Lock()
        self._stop = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()
        self._dropped_security_events = 0
        self._dropped_snapshot_events = 0
        self._tick_count = 0
        self._init_spillover_table()
        self._last_profile_save = time.monotonic()
        self._last_processes: list[ProcessRecord] = []
        self._last_connections: list[ConnectionRecord] = []
        self._last_workload = WorkloadAssessment(label="unknown", confidence=0.0, source="heuristic")
        self._last_ml: Optional[MLTickResult] = None
        self._behavioral_status = "learning"
        self._workload_listeners: list[Callable[[str], None]] = []
        self._health = HealthTracker("defense_engine")
        get_health_registry().register(self._health)

    def register_workload_listener(self, callback: Callable[[str], None]) -> None:
        """Subscribe to workload transitions (used by Assistant governor to unload on gaming)."""
        with self._state_lock:
            if callback not in self._workload_listeners:
                self._workload_listeners.append(callback)

    @property
    def is_active(self) -> bool:
        return self._worker is not None and self._worker.is_alive()

    def _init_spillover_table(self) -> None:
        conn = self.storage.connection()
        conn.execute(
            """CREATE TABLE IF NOT EXISTS defense_alert_spillover (
                   seq INTEGER PRIMARY KEY AUTOINCREMENT,
                   alert_json TEXT NOT NULL
               )"""
        )
        conn.commit()

    def _spill_alert_to_storage(self, alert: Alert) -> bool:
        """Persist overflowed Priority 1 security alert durably into SQLite spillover."""
        try:
            with self._spillover_lock:
                conn = self.storage.connection()
                conn.execute(
                    "INSERT INTO defense_alert_spillover (alert_json) VALUES (?)",
                    (json.dumps(alert.to_dict(), ensure_ascii=False),),
                )
                conn.commit()
                self._spilled_security_events += 1
            return True
        except Exception as exc:
            LOGGER.error("Durable security alert spillover failed: %s", exc)
            return False

    def _pop_spilled_alert(self) -> Optional[Alert]:
        """Decode and validate the oldest durably spilled alert BEFORE deleting its SQLite row."""
        with self._spillover_lock:
            conn = self.storage.connection()
            try:
                row = conn.execute(
                    "SELECT seq, alert_json FROM defense_alert_spillover ORDER BY seq ASC LIMIT 1"
                ).fetchone()
            except Exception as exc:
                LOGGER.warning("Could not query spilled security alert: %s", exc)
                return None
            if row is None:
                return None

            seq = int(row["seq"])
            try:
                raw = json.loads(row["alert_json"])
                if not isinstance(raw, dict):
                    raise ValueError("Spilled alert payload is not a JSON object")
                alert = Alert(
                    id=str(raw.get("id", "")),
                    timestamp=str(raw.get("timestamp", "")),
                    module=str(raw.get("module", "module_b")),
                    severity=raw.get("severity", "warning"),
                    title=str(raw.get("title", "")),
                    signals=dict(raw.get("signals") or {}),
                    grouped_count=int(raw.get("grouped_count", 1)),
                )
            except (ValueError, TypeError, KeyError) as exc:
                # Corrupt row cannot ever be decoded — log loudly and keep it from blocking valid rows.
                self._corrupt_spillover_events += 1
                LOGGER.error("Quarantining corrupt spillover alert seq=%d: %s", seq, exc)
                conn.execute("DELETE FROM defense_alert_spillover WHERE seq = ?", (seq,))
                conn.commit()
                self._health.record_degraded(
                    f"Corrupt spillover security alert row seq={seq} discarded",
                    recoverable=True,
                    corrupt_spillover_events=self._corrupt_spillover_events,
                )
                return None

            # Delete ONLY after successful decode & Alert construction.
            conn.execute("DELETE FROM defense_alert_spillover WHERE seq = ?", (seq,))
            conn.commit()
            return alert

    def _has_spilled_alerts(self) -> bool:
        try:
            with self._spillover_lock:
                row = self.storage.connection().execute(
                    "SELECT 1 FROM defense_alert_spillover LIMIT 1"
                ).fetchone()
                return row is not None
        except Exception:
            return False

    @property
    def spilled_security_events(self) -> int:
        return self._spilled_security_events

    @property
    def dropped_security_events(self) -> int:
        return self._dropped_security_events

    @property
    def dropped_snapshot_events(self) -> int:
        return self._dropped_snapshot_events

    @property
    def dropped_events(self) -> int:
        return self._dropped_security_events + self._dropped_snapshot_events

    @property
    def health(self) -> ComponentHealth:
        snap = self._health.snapshot()
        snap.details["queue_depth"] = self._alert_queue.qsize() + self._snapshot_queue.qsize()
        snap.details["security_queue_depth"] = self._alert_queue.qsize()
        snap.details["snapshot_queue_depth"] = self._snapshot_queue.qsize()
        snap.details["dropped_events"] = self.dropped_events
        snap.details["dropped_security_events"] = self._dropped_security_events
        snap.details["spilled_security_events"] = self._spilled_security_events
        snap.details["dropped_snapshot_events"] = self._dropped_snapshot_events
        return snap

    def submit_snapshot(self, snapshot: SystemSnapshotV2) -> bool:
        """Non-blocking Priority 2 submission from collector_v2 thread."""
        try:
            self._snapshot_queue.put_nowait(snapshot)
            with self._queue_cond:
                self._queue_cond.notify()
            return True
        except queue.Full:
            self._dropped_snapshot_events += 1
            self._health.record_degraded(
                "Defense engine snapshot queue full; dropping telemetry snapshot",
                recoverable=True,
                dropped_snapshot_events=self._dropped_snapshot_events,
                dropped_events=self.dropped_events,
            )
            return False

    def submit_alert(self, alert: Alert) -> bool:
        """Priority 1 submission with durable SQLite spillover when RAM queue is saturated."""
        try:
            self._alert_queue.put_nowait(alert)
            with self._queue_cond:
                self._queue_cond.notify()
            return True
        except queue.Full:
            if self._spill_alert_to_storage(alert):
                self._health.record_degraded(
                    "Defense engine security alert queue saturated; spilling alerts durably to SQLite",
                    recoverable=True,
                    spilled_security_events=self._spilled_security_events,
                )
                with self._queue_cond:
                    self._queue_cond.notify()
                return True
            self._dropped_security_events += 1
            LOGGER.error(
                "DefenseEngine Priority-1 security alert queue & spillover failed; dropped alert %s (total=%d)",
                alert.title,
                self._dropped_security_events,
            )
            self._health.record_degraded(
                "Defense engine security alert queue full and spillover failed; security event lost",
                recoverable=True,
                dropped_security_events=self._dropped_security_events,
                dropped_events=self.dropped_events,
            )
            return False

    def start(self) -> None:
        with self._lifecycle_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._stop.clear()
            self._health.mark_starting(mode=self.response.mode)
            self._worker = threading.Thread(target=self._run_loop, name="aurora-defense-engine", daemon=True)
            self._worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._lifecycle_lock:
            self._stop.set()
            with self._queue_cond:
                self._queue_cond.notify_all()
            worker = self._worker
            if worker is not None:
                worker.join(timeout=timeout)
                if worker.is_alive():
                    err = TimeoutError(f"DefenseEngine worker thread failed to stop within {timeout:.1f}s")
                    self._health.record_error(err, recoverable=False)
                    raise err
                self._worker = None
        try:
            self.profiles.save()
        except Exception as exc:
            LOGGER.warning("Failed to save workload profiles on shutdown: %s", exc)
        self._health.mark_stopped()

    def reload_models(self) -> dict[str, str]:
        loaded = self.ml.reload_models()
        self.workload_engine.set_ml_model(self.ml.workload_model)
        return loaded

    def _pop_alert_fair(self) -> Optional[tuple[str, Any]]:
        """Schedule RAM and SQLite spilled alerts fairly (1:1 alternation) so spillover never starves."""
        if self._prefer_spilled_alert:
            self._prefer_spilled_alert = False
            spilled = self._pop_spilled_alert()
            if spilled is not None:
                self._consecutive_alerts += 1
                return ("alert", spilled)
            try:
                alert = self._alert_queue.get_nowait()
                self._consecutive_alerts += 1
                return ("alert", alert)
            except queue.Empty:
                return None

        self._prefer_spilled_alert = True
        try:
            alert = self._alert_queue.get_nowait()
            self._consecutive_alerts += 1
            return ("alert", alert)
        except queue.Empty:
            spilled = self._pop_spilled_alert()
            if spilled is not None:
                self._consecutive_alerts += 1
                return ("alert", spilled)
            return None

    def _pop_snapshot(self) -> Optional[tuple[str, Any]]:
        try:
            snap = self._snapshot_queue.get_nowait()
            self._consecutive_alerts = 0
            return ("snapshot", snap)
        except queue.Empty:
            return None

    def _dequeue_next(self, timeout: float = 0.2) -> Optional[tuple[str, Any]]:
        """Weighted fair priority scheduler: prioritizes alerts without starving snapshots."""
        # If we already served a burst of alerts and a snapshot is waiting, yield 1 slot
        # to snapshots so telemetry/workload updates are never starved during alert floods.
        if self._consecutive_alerts >= self._max_alert_burst and not self._snapshot_queue.empty():
            snap_item = self._pop_snapshot()
            if snap_item is not None:
                return snap_item

        item = self._pop_alert_fair() or self._pop_snapshot()
        if item is not None:
            return item

        with self._queue_cond:
            if (
                self._alert_queue.empty()
                and self._snapshot_queue.empty()
                and not self._has_spilled_alerts()
                and not self._stop.is_set()
            ):
                self._queue_cond.wait(timeout=timeout)

        return self._pop_alert_fair() or self._pop_snapshot()

    def _run_loop(self) -> None:
        try:
            while (
                not self._stop.is_set()
                or not self._alert_queue.empty()
                or not self._snapshot_queue.empty()
                or self._has_spilled_alerts()
            ):
                item = self._dequeue_next(timeout=0.2)
                if item is None:
                    if not self._stop.is_set():
                        self.response.expire_timed_actions()
                    continue
                kind, payload = item
                try:
                    if kind == "alert":
                        self.process_alert(payload)
                    elif kind == "snapshot":
                        self.process_snapshot(payload)
                except Exception as exc:
                    LOGGER.exception("DefenseEngine failed processing %s event", kind)
                    self._health.record_error(exc, recoverable=True)
        finally:
            try:
                self.profiles.save()
            except Exception as exc:
                LOGGER.warning("Could not persist workload profiles: %s", exc)
            try:
                self.storage.flush()
                self.storage.close()
            except Exception as exc:
                LOGGER.warning("Could not close DefenseEngine thread connection: %s", exc)

    def process_snapshot(self, snapshot: SystemSnapshotV2) -> list[Incident]:
        """Synchronous single-tick pipeline (used by worker thread and deterministic tests)."""
        self._tick_count += 1
        proc_events: list[ProcessLifecycleEvent] = []
        net_events: list[NetworkEvent] = []

        if self._tick_count == 1 or (self._tick_count % self._poll_every == 0):
            self._last_processes, proc_events = self.process_tracker.poll()
            pid_names = {p.pid: p.name for p in self._last_processes}
            self._last_connections, net_events = self.network_tracker.poll(pid_names=pid_names)

        processes = self._last_processes
        connections = self._last_connections
        ext_conns = sum(1 for c in connections if c.is_outbound_external)
        proc_count = len(processes) if processes else len(snapshot.top_cpu_processes)

        vec = extract_feature_vector(
            snapshot,
            process_count=proc_count,
            external_conn_count=ext_conns,
        )

        # 1. Workload classification
        wl = self.workload_engine.classify(
            snapshot,
            processes=processes,
            connections=connections,
            feature_vector=vec.tolist(),
        )

        # 2. Contextual ML + baseline + temporal evaluation
        ml_res = self.ml.evaluate(
            snapshot,
            workload=wl.label,
            processes=processes,
            connections=connections,
            feature_vector=vec,
        )

        # 3. Process & network behavioral analyzers
        signals: list[DetectionSignal] = list(ml_res.signals)
        signals.extend(
            self.process_analyzer.analyze(
                active_processes=processes,
                lifecycle_events=proc_events,
                workload=wl.label,
                unfamiliar_process_names=ml_res.baseline_deviation.unfamiliar_processes,
            )
        )
        signals.extend(
            self.network_analyzer.analyze(
                active_connections=connections,
                network_events=net_events,
                processes_by_pid={p.pid: p for p in processes},
                workload=wl.label,
            )
        )

        # 4. Temporal repetition & multi-stage kill-chain sequences
        if signals:
            signals.extend(self.ml.temporal.observe_signals(signals, workload=wl.label))

        # 5. Trusted-baseline update (NEVER learn from suspicious ticks; auto-freeze on long-term drift)
        was_frozen = self.profiles.is_frozen(wl.label)
        has_suspicious_signal = any(s.severity in {"warning", "critical"} for s in signals) or ml_res.is_anomalous
        self.profiles.update(
            wl.label,
            {
                "cpu_pct": snapshot.cpu_pct,
                "ram_pct": snapshot.ram_pct,
                "disk_pct": snapshot.disk_pct,
                "bandwidth_kbps": snapshot.bandwidth_kbps,
                "packet_rate_pps": snapshot.packet_rate_pps,
                "gpu_util_pct": snapshot.gpu_util_pct,
                "process_count": float(proc_count),
                "external_connections": float(ext_conns),
            },
            process_names=[p.name for p in processes if p.cpu_percent >= 1.0][:20],
            confidence=wl.confidence,
            trusted=not has_suspicious_signal,
        )

        # If long-term drift just froze this workload's baseline, persist immediately,
        # record degraded health, and emit a baseline_long_term_drift warning signal.
        if not was_frozen and self.profiles.is_frozen(wl.label):
            finfo = self.profiles.frozen_report(wl.label) or {}
            drifted_list = finfo.get("drifted_metrics", [])
            self.profiles.save()
            self._last_profile_save = time.monotonic()
            self._health.record_degraded(
                f"Workload '{wl.label}' baseline frozen due to long-term drift ({'; '.join(drifted_list)})",
                recoverable=True,
                frozen_workload=wl.label,
            )
            signals.append(
                DetectionSignal(
                    source="baseline_deviation",
                    rule_id="baseline_long_term_drift",
                    title=f"Long-term baseline drift froze '{wl.label}' learning",
                    description=(
                        f"Cumulative drift detected against trusted anchor for '{wl.label}': "
                        f"{'; '.join(drifted_list)}. Baseline updates frozen pending operator review or rollback."
                    ),
                    severity="warning",
                    confidence=0.62,
                    workload=wl.label,
                    evidence={"frozen_report": finfo},
                )
            )
            has_suspicious_signal = True

        # Periodically persist learned profiles every 60 seconds
        if time.monotonic() - self._last_profile_save >= 60.0:
            self.profiles.save()
            self._last_profile_save = time.monotonic()

        # 6. Incident correlation & autonomous/assisted response
        # Only escalate to security Incidents when backed by at least one concrete host/OS
        # security signal (process, network, file, event_log) or a multi-stage kill-chain
        # sequence. Pure system-wide statistical/ML drift (e.g., browsing bandwidth/RAM shift)
        # updates `behavioral_status` without flooding the Incident list with false alarms.
        _STAT_ONLY = {"ml_anomaly", "baseline_deviation", "temporal"}
        has_concrete_security_signal = any(
            (s.source not in _STAT_ONLY) or (s.rule_id == "temporal_activity_sequence")
            for s in signals
        )
        incidents: list[Incident] = []
        if signals and has_concrete_security_signal:
            wl_ctx = {
                "label": wl.label,
                "confidence": round(wl.confidence, 3),
                "source": wl.source,
                "violated_metrics": ml_res.baseline_deviation.violated_metrics,
            }
            ev_snap = {
                "captured_at": snapshot.timestamp,
                "cpu_pct": snapshot.cpu_pct,
                "ram_pct": snapshot.ram_pct,
                "bandwidth_kbps": snapshot.bandwidth_kbps,
                "gpu_util_pct": snapshot.gpu_util_pct,
                "workload": wl.to_dict(),
                "active_process_count": proc_count,
                "external_connections": ext_conns,
            }
            incidents = self.incidents.ingest_signals(
                signals,
                workload_context=wl_ctx,
                evidence_snapshot=ev_snap,
            )
            for inc in incidents:
                self.response.handle_incident(inc)

        # 7. TTL expiry check for temporary network blocks
        self.response.expire_timed_actions()

        # 8. Update observable status for UI
        if has_suspicious_signal:
            status = "anomalous"
        elif not ml_res.baseline_deviation.is_mature and ml_res.ml_score is None:
            status = "learning"
        elif ml_res.combined_score >= 0.45:
            status = "elevated"
        else:
            status = "normal"

        with self._state_lock:
            self._last_workload = wl
            self._last_ml = ml_res
            self._behavioral_status = status
            listeners = list(self._workload_listeners) if wl.transition is not None else []

        for cb in listeners:
            try:
                cb(wl.label)
            except Exception as exc:
                LOGGER.warning("Workload listener callback failed: %s", exc)

        self._health.record_success(
            ticks=self._tick_count,
            workload=wl.label,
            behavioral_status=status,
            inference_ms=round(ml_res.inference_latency_ms, 2),
        )
        return incidents

    def process_alert(self, alert: Alert) -> list[Incident]:
        """Ingest a Module B file or Event Log alert into temporal + incident correlation."""
        with self._state_lock:
            wl = self._last_workload
        sig = alert_to_signal(alert, workload=wl.label)
        if sig is None:
            return []
        signals = [sig]
        signals.extend(self.ml.temporal.observe_signals(signals, workload=wl.label))
        incidents = self.incidents.ingest_signals(
            signals,
            workload_context={"label": wl.label, "confidence": round(wl.confidence, 3), "source": wl.source},
            evidence_snapshot={"alert": alert.to_dict()},
        )
        for inc in incidents:
            self.response.handle_incident(inc)
        return incidents

    def state_snapshot(self) -> DefenseStateSnapshot:
        """Return a consistent, lock-protected snapshot for the UI and CLI."""
        with self._state_lock:
            wl = self._last_workload
            ml = self._last_ml
            beh = self._behavioral_status
            proc_cnt = len(self._last_processes)
            ext_cnt = sum(1 for c in self._last_connections if c.is_outbound_external)

        reg = get_health_registry()
        health_map = {k: v.to_dict() for k, v in reg.snapshot_all().items()}
        return DefenseStateSnapshot(
            mode=self.response.mode,
            emergency_disabled=self.response.emergency_disabled,
            workload=wl.label,
            workload_confidence=wl.confidence,
            workload_source=wl.source,
            behavioral_status=beh,
            ml_status=self.ml.status_summary(),
            baseline_summary=self.profiles.summary(),
            health_summary=health_map,
            overall_health=reg.overall_state(),
            queue_depth=self._alert_queue.qsize() + self._snapshot_queue.qsize(),
            dropped_events=self.dropped_events,
            latest_inference_ms=ml.inference_latency_ms if ml else 0.0,
            latest_combined_score=ml.combined_score if ml else 0.0,
            active_processes_count=proc_cnt,
            external_connections_count=ext_cnt,
            recent_transitions=[t.to_dict() for t in self.workload_engine.transitions[-8:]],
        )
