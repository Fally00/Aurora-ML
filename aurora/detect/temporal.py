"""Temporal anomaly detection: sustained deviations, CUSUM shifts, repetition, and sequences."""

from __future__ import annotations

import time
from collections import defaultdict, deque
from typing import Optional, Sequence

from aurora.detect.signals import DetectionSignal


class TemporalAnomalyDetector:
    """Evaluates behavioral persistence and multi-step sequences over sliding windows."""

    def __init__(
        self,
        *,
        window_size: int = 12,
        sustained_hits_required: int = 6,
        cusum_drift: float = 0.35,
        cusum_threshold: float = 2.5,
        repeat_window_seconds: float = 300.0,
        repeat_threshold: int = 3,
        sequence_window_seconds: float = 120.0,
    ) -> None:
        self._window_size = max(3, window_size)
        self._sustained_hits = min(max(2, sustained_hits_required), self._window_size)
        self._cusum_drift = cusum_drift
        self._cusum_threshold = cusum_threshold
        self._repeat_window = repeat_window_seconds
        self._repeat_threshold = repeat_threshold
        self._sequence_window = sequence_window_seconds

        # Sliding window of (timestamp_mono, score, is_anomalous)
        self._score_window: deque[tuple[float, float, bool]] = deque(maxlen=self._window_size)
        self._cusum_pos: float = 0.0
        self._sustained_since: Optional[float] = None
        self._last_sustained_emit: Optional[float] = None
        self._last_cusum_emit: Optional[float] = None

        # entity_key -> deque of monotonic timestamps
        self._rule_repeats: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=32))
        # Recent tagged security events for multi-stage sequence correlation: (ts, stage, signal)
        self._stage_events: deque[tuple[float, str, DetectionSignal]] = deque(maxlen=256)
        self._last_sequence_emit: dict[str, float] = {}

    def observe_score(
        self,
        score: float,
        *,
        is_anomalous: bool,
        workload: str,
        top_contributors: Sequence[str] = (),
        model_version: Optional[str] = None,
        now_monotonic: Optional[float] = None,
    ) -> list[DetectionSignal]:
        """Update temporal anomaly buffers and emit sustained/shift detections."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        self._score_window.append((now, float(score), bool(is_anomalous)))
        signals: list[DetectionSignal] = []

        # 1. Sustained anomaly detection (suppresses 1-second glitches)
        hits = sum(1 for _, _, flag in self._score_window if flag)
        if is_anomalous:
            if self._sustained_since is None:
                self._sustained_since = now
        elif hits <= 1:
            self._sustained_since = None

        if hits >= self._sustained_hits and (
            self._last_sustained_emit is None or (now - self._last_sustained_emit) >= 30.0
        ):
            duration = (now - self._sustained_since) if self._sustained_since is not None else float(hits)
            avg_score = sum(s for _, s, _ in self._score_window) / len(self._score_window)
            self._last_sustained_emit = now
            signals.append(
                DetectionSignal(
                    source="temporal",
                    rule_id="temporal_sustained_anomaly",
                    title=f"Sustained behavioral anomaly during {workload} ({hits}/{len(self._score_window)} ticks)",
                    description=(
                        f"Resource/behavioral anomaly persisted for {duration:.0f}s during {workload} "
                        f"(mean score {avg_score:.2f}; drivers: {', '.join(top_contributors) or 'multiple features'})."
                    ),
                    severity="warning",
                    confidence=min(0.85, 0.45 + 0.4 * avg_score),
                    workload=workload,
                    model_version=model_version,
                    duration_seconds=duration,
                    evidence={
                        "hits": hits,
                        "window": len(self._score_window),
                        "mean_score": round(avg_score, 3),
                        "top_contributors": list(top_contributors),
                    },
                )
            )

        # 2. One-sided CUSUM change-point detection for sudden persistent shifts
        self._cusum_pos = max(0.0, self._cusum_pos + (float(score) - self._cusum_drift))
        if self._cusum_pos >= self._cusum_threshold and (
            self._last_cusum_emit is None or (now - self._last_cusum_emit) >= 60.0
        ):
            cusum_val = self._cusum_pos
            self._cusum_pos = 0.0
            self._last_cusum_emit = now
            signals.append(
                DetectionSignal(
                    source="temporal",
                    rule_id="temporal_regime_shift",
                    title=f"Sudden behavioral shift detected in {workload} workload",
                    description=(
                        f"Cumulative anomaly drift crossed threshold (CUSUM={cusum_val:.2f}) "
                        f"relative to the active {workload} profile."
                    ),
                    severity="warning",
                    confidence=0.62,
                    workload=workload,
                    model_version=model_version,
                    duration_seconds=float(len(self._score_window)),
                    evidence={
                        "cusum": round(cusum_val, 3),
                        "latest_score": round(score, 3),
                        "top_contributors": list(top_contributors),
                    },
                )
            )

        return signals

    def observe_signals(
        self,
        new_signals: Sequence[DetectionSignal],
        *,
        workload: str,
        now_monotonic: Optional[float] = None,
    ) -> list[DetectionSignal]:
        """Detect repeated suspicious behavior and multi-stage attack sequences."""
        now = time.monotonic() if now_monotonic is None else now_monotonic
        emitted: list[DetectionSignal] = []

        # Prune stale sequence events.
        while self._stage_events and (now - self._stage_events[0][0]) > self._sequence_window:
            self._stage_events.popleft()

        for sig in new_signals:
            if sig.source == "temporal":
                continue

            # Track repetition per (rule_id, entity)
            entity = sig.process_name or sig.file_path or sig.remote_endpoint or sig.rule_id
            rkey = f"{sig.rule_id}:{entity}"
            bucket = self._rule_repeats[rkey]
            bucket.append(now)
            while bucket and (now - bucket[0]) > self._repeat_window:
                bucket.popleft()
            if len(bucket) == self._repeat_threshold:
                duration = bucket[-1] - bucket[0]
                emitted.append(
                    DetectionSignal(
                        source="temporal",
                        rule_id="temporal_repeated_behavior",
                        title=f"Repeated suspicious activity: {sig.title} ({len(bucket)}x)",
                        description=(
                            f"Rule '{sig.rule_id}' triggered {len(bucket)} times over {duration:.0f}s "
                            f"for {entity} during {workload}."
                        ),
                        severity="warning",
                        confidence=min(0.85, sig.confidence + 0.12),
                        workload=workload,
                        pid=sig.pid,
                        process_name=sig.process_name,
                        exe_path=sig.exe_path,
                        file_path=sig.file_path,
                        remote_endpoint=sig.remote_endpoint,
                        duration_seconds=duration,
                        evidence={
                            "repeated_rule": sig.rule_id,
                            "repeat_count": len(bucket),
                            "entity": entity,
                        },
                    )
                )

            # Classify into coarse kill-chain stages for sequence detection.
            stage = _classify_stage(sig)
            if stage is not None:
                self._stage_events.append((now, stage, sig))

        # Check high-value multi-stage sequences within the sliding window:
        stages_present = {stage for _, stage, _ in self._stage_events}
        emitted.extend(self._check_sequence(
            "seq_drop_exec_egress",
            {"file_drop_or_persist", "suspicious_exec", "suspicious_egress"},
            stages_present,
            "Multi-stage sequence: executable drop/persistence + suspicious execution + outbound network",
            0.88,
            workload,
            now,
        ))
        emitted.extend(self._check_sequence(
            "seq_suspicious_and_evasion",
            {"suspicious_exec", "defense_evasion"},
            stages_present,
            "Multi-stage sequence: suspicious execution followed by log clear / defense evasion",
            0.92,
            workload,
            now,
        ))
        return emitted

    def _check_sequence(
        self,
        seq_id: str,
        required: set[str],
        present: set[str],
        title: str,
        confidence: float,
        workload: str,
        now: float,
    ) -> list[DetectionSignal]:
        if not required.issubset(present):
            return []
        last_emit = self._last_sequence_emit.get(seq_id)
        if last_emit is not None and (now - last_emit) < self._sequence_window:
            return []
        self._last_sequence_emit[seq_id] = now
        matching = [sig for _, stage, sig in self._stage_events if stage in required]
        first_ts = min(ts for ts, stage, _ in self._stage_events if stage in required)
        primary_proc = next((s for s in matching if s.pid is not None), None)
        primary_file = next((s for s in matching if s.file_path is not None), None)
        primary_net = next((s for s in matching if s.remote_endpoint is not None), None)
        return [
            DetectionSignal(
                source="temporal",
                rule_id=seq_id,
                title=title,
                description=(
                    f"Observed correlated attack stages ({', '.join(sorted(required))}) "
                    f"within {now - first_ts:.0f}s during {workload} workload."
                ),
                severity="critical",
                confidence=confidence,
                workload=workload,
                pid=primary_proc.pid if primary_proc else None,
                process_name=primary_proc.process_name if primary_proc else None,
                exe_path=primary_proc.exe_path if primary_proc else None,
                file_path=primary_file.file_path if primary_file else None,
                remote_endpoint=primary_net.remote_endpoint if primary_net else None,
                duration_seconds=max(0.0, now - first_ts),
                evidence={
                    "stages": sorted(required),
                    "component_rules": sorted({s.rule_id for s in matching}),
                },
            )
        ]


def _classify_stage(sig: DetectionSignal) -> Optional[str]:
    if sig.source == "event_log" and (sig.event_id in {1102, 104, 5001} or "clear" in sig.rule_id):
        return "defense_evasion"
    if sig.rule_id in {"proc_shadow_delete", "proc_defender_tamper"}:
        return "defense_evasion"
    if sig.source == "file_monitor" and sig.severity in {"warning", "critical"}:
        if sig.evidence.get("executable") or sig.evidence.get("startup_path") or sig.evidence.get("critical_path"):
            return "file_drop_or_persist"
    if sig.source == "process_behavior" and sig.severity in {"warning", "critical"}:
        return "suspicious_exec"
    if sig.source == "network_behavior" and sig.severity in {"warning", "critical"}:
        return "suspicious_egress"
    return None
