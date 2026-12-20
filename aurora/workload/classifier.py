"""Workload-aware classification with confidence scoring, abstention, and hysteresis."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional, Protocol, Sequence

from Core.schema_v2 import SystemSnapshotV2
from aurora.telemetry.network_tracker import ConnectionRecord
from aurora.telemetry.process_tracker import ProcessRecord

LOGGER = logging.getLogger(__name__)

WORKLOAD_LABELS: tuple[str, ...] = ("idle", "browsing", "compile", "gaming", "stress", "unknown")

_BROWSER_EXES = frozenset({
    "chrome.exe", "msedge.exe", "firefox.exe", "brave.exe", "opera.exe",
    "vivaldi.exe", "arc.exe", "waterfox.exe", "iexplore.exe", "safari",
    "chromium", "chrome", "firefox",
})

_COMPILER_EXES = frozenset({
    "cl.exe", "link.exe", "lib.exe", "msbuild.exe", "rustc.exe", "cargo.exe",
    "gcc.exe", "g++.exe", "clang.exe", "clang++.exe", "lld.exe", "ld.exe",
    "javac.exe", "cmake.exe", "ninja.exe", "nmake.exe", "dotnet.exe",
    "go.exe", "tsc.exe", "esbuild.exe", "pyinstaller.exe", "cython.exe",
    "gcc", "g++", "clang", "rustc", "cargo", "make", "ninja", "cmake",
})

_DEV_ENV_EXES = frozenset({
    "code.exe", "devenv.exe", "pycharm64.exe", "idea64.exe", "clion64.exe",
    "rider64.exe", "goland64.exe", "windbg.exe", "pytest.exe",
})

_STRESS_EXES = frozenset({
    "prime95.exe", "furmark.exe", "cinebench.exe", "occt.exe", "aida64.exe",
    "linpack.exe", "3dmark.exe", "geekbench6.exe", "crystaldiskmark64.exe",
    "fio.exe", "stress-ng", "stress", "sysbench", "memtest64.exe",
})

_GAME_HINT_EXES = frozenset({
    "unrealcefsubprocess.exe", "unitycrashhandler64.exe", "easyanticheat.exe",
    "battleye.exe", "valorant-win64-shipping.exe", "cs2.exe", "dota2.exe",
    "cyberpunk2077.exe", "eldenring.exe", "gta5.exe", "fortniteclient-win64-shipping.exe",
    "minecraft.exe", "javaw.exe", "overwatch.exe", "r5apex.exe", "hl2.exe",
})

_GAME_LAUNCHER_EXES = frozenset({
    "steam.exe", "epicgameslauncher.exe", "riotclientservices.exe",
    "battle.net.exe", "gog galaxy.exe", "eadesktop.exe",
})


class MLWorkloadPredictor(Protocol):
    """Protocol satisfied by the NumPy softmax workload model."""

    def predict_proba(self, feature_vector: Sequence[float]) -> dict[str, float]: ...


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass(frozen=True, slots=True)
class WorkloadTransition:
    """Recorded transition from one workload state to another."""

    from_label: str
    to_label: str
    timestamp: str
    confidence: float
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "from_label": self.from_label,
            "to_label": self.to_label,
            "timestamp": self.timestamp,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class WorkloadAssessment:
    """Result of evaluating the active system workload."""

    label: str
    confidence: float
    source: str  # "heuristic" | "hybrid" | "manual"
    probabilities: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    inferred_label: str = "unknown"
    inferred_confidence: float = 0.0
    transition: Optional[WorkloadTransition] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "confidence": round(self.confidence, 3),
            "source": self.source,
            "probabilities": {k: round(v, 3) for k, v in self.probabilities.items()},
            "reasons": list(self.reasons),
            "inferred_label": self.inferred_label,
            "inferred_confidence": round(self.inferred_confidence, 3),
            "transition": self.transition.to_dict() if self.transition else None,
        }


def _softmax(scores: dict[str, float]) -> dict[str, float]:
    max_v = max(scores.values())
    exps = {k: math.exp(v - max_v) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {k: v / total for k, v in exps.items()}


class WorkloadEngine:
    """Workload-aware classifier combining process context, resources, and optional ML."""

    def __init__(
        self,
        *,
        ml_model: Optional[MLWorkloadPredictor] = None,
        abstain_threshold: float = 0.45,
        min_margin: float = 0.08,
        dwell_samples: int = 3,
    ) -> None:
        self._ml_model = ml_model
        self._abstain_threshold = abstain_threshold
        self._min_margin = min_margin
        self._dwell_samples = max(1, dwell_samples)
        self._current_label: str = "unknown"
        self._pending_label: Optional[str] = None
        self._pending_count: int = 0
        self._transitions: deque[WorkloadTransition] = deque(maxlen=64)
        self._manual_override: Optional[str] = None

    @property
    def current_label(self) -> str:
        return self._manual_override or self._current_label

    @property
    def manual_override(self) -> Optional[str]:
        return self._manual_override

    @property
    def transitions(self) -> list[WorkloadTransition]:
        return list(self._transitions)

    def set_ml_model(self, model: Optional[MLWorkloadPredictor]) -> None:
        self._ml_model = model

    def set_manual_override(self, label: Optional[str]) -> None:
        if label is None:
            self._manual_override = None
            return
        cleaned = label.strip().lower()
        if cleaned not in WORKLOAD_LABELS:
            raise ValueError(f"Unsupported workload label: {label!r}")
        self._manual_override = cleaned

    def classify(
        self,
        snapshot: SystemSnapshotV2,
        *,
        processes: Sequence[ProcessRecord] = (),
        connections: Sequence[ConnectionRecord] = (),
        feature_vector: Optional[Sequence[float]] = None,
    ) -> WorkloadAssessment:
        """Classify the current workload with calibrated confidence and hysteresis."""
        scores, reasons = self._score_evidence(snapshot, processes, connections)
        probs = _softmax(scores)
        source = "heuristic"

        if self._ml_model is not None and feature_vector is not None:
            try:
                ml_probs = self._ml_model.predict_proba(feature_vector)
                if ml_probs:
                    # Fuse ML probability (0.45) with live process/resource evidence (0.55).
                    fused: dict[str, float] = {}
                    for label in ("idle", "browsing", "compile", "gaming", "stress"):
                        fused[label] = 0.55 * probs.get(label, 0.0) + 0.45 * float(ml_probs.get(label, 0.0))
                    total = sum(fused.values()) or 1.0
                    probs = {k: v / total for k, v in fused.items()}
                    source = "hybrid"
                    reasons.append("ml-fused")
            except Exception as exc:
                LOGGER.warning("Workload ML predictor failed; falling back to heuristic evidence: %s", exc)

        ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
        top_label, top_prob = ranked[0]
        second_prob = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_prob - second_prob

        # Abstain to "unknown" when evidence is weak or ambiguous rather than guessing.
        if top_prob < self._abstain_threshold or (top_label != "idle" and margin < self._min_margin):
            candidate = "unknown"
            candidate_conf = round(max(0.0, 1.0 - top_prob), 3)
            reasons.append(f"abstained (top={top_label}:{top_prob:.2f}, margin={margin:.2f})")
        else:
            candidate = top_label
            candidate_conf = top_prob

        transition = self._apply_hysteresis(candidate, candidate_conf, reasons)

        if self._manual_override is not None:
            return WorkloadAssessment(
                label=self._manual_override,
                confidence=1.0,
                source="manual",
                probabilities=probs,
                reasons=[f"manual override ({self._manual_override})"] + reasons,
                inferred_label=self._current_label,
                inferred_confidence=candidate_conf,
                transition=transition,
            )

        return WorkloadAssessment(
            label=self._current_label,
            confidence=candidate_conf if self._current_label == candidate else max(0.35, probs.get(self._current_label, 0.35)),
            source=source,
            probabilities=probs,
            reasons=reasons,
            inferred_label=self._current_label,
            inferred_confidence=candidate_conf,
            transition=transition,
        )

    def _apply_hysteresis(
        self, candidate: str, confidence: float, reasons: list[str]
    ) -> Optional[WorkloadTransition]:
        if candidate == self._current_label:
            self._pending_label = None
            self._pending_count = 0
            return None

        # Bootstrap immediately out of initial unknown state if confident, or on very strong signal.
        fast_switch = (
            (self._current_label == "unknown" and confidence >= 0.55)
            or confidence >= 0.85
        )
        if fast_switch:
            self._pending_label = candidate
            self._pending_count = self._dwell_samples
        elif self._pending_label == candidate:
            self._pending_count += 1
        else:
            self._pending_label = candidate
            self._pending_count = 1

        if self._pending_count >= self._dwell_samples:
            old = self._current_label
            self._current_label = candidate
            self._pending_label = None
            self._pending_count = 0
            transition = WorkloadTransition(
                from_label=old,
                to_label=candidate,
                timestamp=_utc_now(),
                confidence=confidence,
                reason="; ".join(reasons[:3]) or "signal shift",
            )
            self._transitions.append(transition)
            return transition
        return None

    def _score_evidence(
        self,
        snap: SystemSnapshotV2,
        processes: Sequence[ProcessRecord],
        connections: Sequence[ConnectionRecord],
    ) -> tuple[dict[str, float], list[str]]:
        """Compute interpretable log-odds evidence per workload class."""
        scores = {"idle": 0.0, "browsing": 0.0, "compile": 0.0, "gaming": 0.0, "stress": 0.0}
        reasons: list[str] = []

        # Collect process names from both ProcessTracker and snapshot top lists.
        proc_cpu: dict[str, float] = {}
        for proc in processes:
            key = proc.name.casefold()
            proc_cpu[key] = proc_cpu.get(key, 0.0) + proc.cpu_percent
        for top_p in snap.top_cpu_processes:
            key = top_p.name.casefold()
            proc_cpu[key] = max(proc_cpu.get(key, 0.0), top_p.cpu_percent)

        gpu_proc_mb: dict[str, float] = {}
        for gpu_p in snap.top_gpu_processes:
            key = gpu_p.name.casefold()
            gpu_proc_mb[key] = max(gpu_proc_mb.get(key, 0.0), gpu_p.gpu_memory_mb or 0.0)

        cpu = float(snap.cpu_pct)
        ram = float(snap.ram_pct)
        bw = float(snap.bandwidth_kbps)
        pps = float(snap.packet_rate_pps)
        gpu = float(snap.gpu_util_pct) if snap.gpu_util_pct is not None else 0.0
        vram_mb = float(snap.gpu_mem_used_mb) if snap.gpu_mem_used_mb is not None else 0.0

        browser_cpu = sum(v for k, v in proc_cpu.items() if k in _BROWSER_EXES)
        compiler_cpu = sum(v for k, v in proc_cpu.items() if k in _COMPILER_EXES)
        compiler_present = any(k in _COMPILER_EXES for k in proc_cpu)
        dev_env_present = any(k in _DEV_ENV_EXES for k in proc_cpu)
        stress_present = any(k in _STRESS_EXES for k in proc_cpu)
        game_hint_present = any(k in _GAME_HINT_EXES for k in proc_cpu)
        launcher_present = any(k in _GAME_LAUNCHER_EXES for k in proc_cpu)
        browser_connections = sum(
            1 for c in connections if c.process_name.casefold() in _BROWSER_EXES and c.is_outbound_external
        )

        # ── 1. IDLE (explicit positive definition of quietness) ──────────
        quiet_cpu = cpu < 12.0 and (snap.cpu_rolling_mean < 16.0 or snap.cpu_rolling_mean == 0.0)
        quiet_gpu = gpu < 10.0
        quiet_net = bw < 200.0 and pps < 80.0
        no_heavy_workload_proc = (
            not compiler_present
            and not stress_present
            and not game_hint_present
            and browser_cpu < 4.0
        )
        if quiet_cpu and quiet_gpu and quiet_net and no_heavy_workload_proc:
            scores["idle"] += 3.2
            if cpu < 6.0 and bw < 50.0:
                scores["idle"] += 1.0
            reasons.append(f"quiet system (CPU {cpu:.1f}%, GPU {gpu:.1f}%, net {bw:.0f} kbps)")
        elif cpu > 25.0 or gpu > 20.0 or bw > 1000.0:
            scores["idle"] -= 2.5

        # ── 2. COMPILE ───────────────────────────────────────────────────
        if compiler_present:
            scores["compile"] += 3.0
            reasons.append("compiler/build tool active")
            if compiler_cpu >= 10.0 or cpu >= 35.0:
                scores["compile"] += 1.5
        if dev_env_present and cpu >= 40.0 and gpu < 20.0:
            scores["compile"] += 1.4
            reasons.append("IDE + elevated CPU")
        if cpu >= 50.0 and gpu < 15.0 and not stress_present and not game_hint_present:
            scores["compile"] += 0.6

        # ── 3. GAMING ────────────────────────────────────────────────────
        if game_hint_present:
            scores["gaming"] += 3.2
            reasons.append("game engine process detected")
        if gpu >= 35.0:
            scores["gaming"] += 2.4
            reasons.append(f"GPU active ({gpu:.1f}%)")
            if vram_mb >= 1024.0:
                scores["gaming"] += 1.2
        elif gpu >= 18.0 and vram_mb >= 768.0 and not stress_present:
            scores["gaming"] += 1.4
        if launcher_present and gpu >= 25.0:
            scores["gaming"] += 0.8
        if any(mb >= 800.0 for k, mb in gpu_proc_mb.items() if k not in _BROWSER_EXES):
            scores["gaming"] += 1.2

        # ── 4. BROWSING ──────────────────────────────────────────────────
        browser_active = browser_cpu >= 2.0 or browser_connections >= 2 or (
            any(k in _BROWSER_EXES for k in proc_cpu) and (bw >= 150.0 or cpu >= 8.0)
        )
        if browser_active:
            scores["browsing"] += 2.6
            reasons.append(f"browser activity (CPU {browser_cpu:.1f}%, net {bw:.0f} kbps)")
            if 5.0 <= cpu <= 55.0 and gpu < 30.0:
                scores["browsing"] += 0.9
            if bw >= 250.0 or browser_connections >= 3:
                scores["browsing"] += 0.9
        elif bw >= 500.0 and cpu < 35.0 and gpu < 20.0 and not compiler_present:
            scores["browsing"] += 1.1

        # ── 5. STRESS / BENCHMARKING ─────────────────────────────────────
        if stress_present:
            scores["stress"] += 4.2
            reasons.append("benchmark/stress tool active")
        if cpu >= 88.0 and not compiler_present and not game_hint_present:
            scores["stress"] += 2.4
            if ram >= 75.0 or gpu >= 80.0:
                scores["stress"] += 1.4
                reasons.append(f"multi-resource saturation (CPU {cpu:.1f}%, RAM {ram:.1f}%, GPU {gpu:.1f}%)")
            else:
                reasons.append(f"sustained extreme CPU ({cpu:.1f}%)")
        if gpu >= 92.0 and not game_hint_present and cpu >= 50.0:
            scores["stress"] += 1.5

        return scores, reasons
