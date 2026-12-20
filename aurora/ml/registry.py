"""Safe, SHA-256 verified, versioned local model registry with rollback.

Never deserializes pickle or joblib files. All weights are stored in ``.npz``
loaded strictly with ``allow_pickle=False`` alongside JSON metadata and a
SHA-256 manifest.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Optional, Union

import numpy as np

from aurora.ml.features import FEATURE_SCHEMA_VERSION, feature_schema_hash
from aurora.ml.models import IsolationForestModel, SoftmaxWorkloadModel
from config import MODELS_DIR

LOGGER = logging.getLogger(__name__)

ModelObject = Union[IsolationForestModel, SoftmaxWorkloadModel]
_SAFE_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")
_FORBIDDEN_SUFFIXES = {".pkl", ".pickle", ".joblib", ".dill"}


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model artifact fails SHA-256, schema, or format verification."""


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(256 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _validate_identifier(value: str, kind: str) -> str:
    if not value or not _SAFE_NAME_RE.fullmatch(value) or ".." in value:
        raise ValueError(f"Invalid model {kind}: {value!r}")
    return value


@dataclass(frozen=True)
class ModelManifest:
    """Provenance and integrity record for a versioned model artifact."""

    name: str
    version: str
    model_type: str
    feature_schema_version: str
    feature_schema_hash: str
    created_at: str
    files_sha256: dict[str, str]
    dataset_fingerprint: str = ""
    split_policy: str = ""
    seed: int = 42
    metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "model_type": self.model_type,
            "feature_schema_version": self.feature_schema_version,
            "feature_schema_hash": self.feature_schema_hash,
            "created_at": self.created_at,
            "files_sha256": dict(self.files_sha256),
            "dataset_fingerprint": self.dataset_fingerprint,
            "split_policy": self.split_policy,
            "seed": self.seed,
            "metrics": dict(self.metrics),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ModelManifest":
        return cls(
            name=str(raw["name"]),
            version=str(raw["version"]),
            model_type=str(raw["model_type"]),
            feature_schema_version=str(raw["feature_schema_version"]),
            feature_schema_hash=str(raw["feature_schema_hash"]),
            created_at=str(raw["created_at"]),
            files_sha256={str(k): str(v) for k, v in dict(raw["files_sha256"]).items()},
            dataset_fingerprint=str(raw.get("dataset_fingerprint", "")),
            split_policy=str(raw.get("split_policy", "")),
            seed=int(raw.get("seed", 42)),
            metrics=dict(raw.get("metrics", {})),
        )


class ModelRegistry:
    """Manages versioned, SHA-256-verified models with atomic activation and rollback."""

    def __init__(self, root: str | Path = MODELS_DIR) -> None:
        self.root = Path(root)

    def _model_dir(self, name: str) -> Path:
        return self.root / _validate_identifier(name, "name")

    def _version_dir(self, name: str, version: str) -> Path:
        return self._model_dir(name) / _validate_identifier(version, "version")

    def _active_file(self, name: str) -> Path:
        return self._model_dir(name) / "active.json"

    def save(
        self,
        name: str,
        model: ModelObject,
        *,
        version: Optional[str] = None,
        dataset_fingerprint: str = "",
        split_policy: str = "",
        metrics: Optional[Mapping[str, Any]] = None,
        activate: bool = True,
    ) -> ModelManifest:
        """Persist a model version with SHA-256 manifest and optionally activate it."""
        safe_name = _validate_identifier(name, "name")
        ver = _validate_identifier(
            version or datetime.now(timezone.utc).strftime("v%Y%m%dT%H%M%SZ"),
            "version",
        )
        vdir = self._version_dir(safe_name, ver)
        vdir.mkdir(parents=True, exist_ok=True)

        metadata, arrays = model.to_artifacts()
        model_json = vdir / "model.json"
        weights_npz = vdir / "weights.npz"
        model_json.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
        np.savez_compressed(weights_npz, **arrays)

        files_sha = {
            "model.json": _sha256_file(model_json),
            "weights.npz": _sha256_file(weights_npz),
        }
        manifest = ModelManifest(
            name=safe_name,
            version=ver,
            model_type=model.model_type,
            feature_schema_version=model.schema_version,
            feature_schema_hash=model.schema_hash,
            created_at=_utc_now(),
            files_sha256=files_sha,
            dataset_fingerprint=dataset_fingerprint,
            split_policy=split_policy,
            seed=model.seed,
            metrics=dict(metrics or {}),
        )
        manifest_path = vdir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

        if activate:
            self.activate(safe_name, ver)
        return manifest

    def activate(self, name: str, version: str) -> ModelManifest:
        """Verify integrity of ``version`` and atomically set it as active."""
        manifest = self.verify_version(name, version)
        active_path = self._active_file(name)
        history: list[str] = []
        if active_path.exists():
            try:
                old = json.loads(active_path.read_text(encoding="utf-8"))
                history = [str(v) for v in old.get("history", [])]
                prev_active = old.get("active_version")
                if prev_active and prev_active != version:
                    history.append(str(prev_active))
            except (OSError, ValueError):
                history = []
        payload = {
            "active_version": version,
            "updated_at": _utc_now(),
            "history": history[-20:],
        }
        active_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = active_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, active_path)
        return manifest

    def rollback(self, name: str) -> ModelManifest:
        """Roll back to the most recent previously active verified version."""
        active_path = self._active_file(name)
        if not active_path.exists():
            raise FileNotFoundError(f"No active pointer found for model {name!r}")
        data = json.loads(active_path.read_text(encoding="utf-8"))
        history = [str(v) for v in data.get("history", [])]
        if not history:
            raise ValueError(f"No prior version available to roll back model {name!r}")

        target = history.pop()
        manifest = self.verify_version(name, target)
        payload = {
            "active_version": target,
            "updated_at": _utc_now(),
            "history": history,
        }
        tmp = active_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp, active_path)
        return manifest

    def get_active_version(self, name: str) -> Optional[str]:
        active_path = self._active_file(name)
        if not active_path.exists():
            return None
        try:
            data = json.loads(active_path.read_text(encoding="utf-8"))
            ver = data.get("active_version")
            return str(ver) if ver else None
        except (OSError, ValueError):
            return None

    def list_models(self) -> dict[str, dict[str, Any]]:
        if not self.root.exists():
            return {}
        summary: dict[str, dict[str, Any]] = {}
        for child in sorted(self.root.iterdir()):
            if not child.is_dir():
                continue
            versions = sorted(
                d.name for d in child.iterdir()
                if d.is_dir() and (d / "manifest.json").exists()
            )
            if not versions:
                continue
            active = self.get_active_version(child.name)
            verified = False
            manifest_metrics: dict[str, Any] = {}
            if active:
                try:
                    m = self.verify_version(child.name, active)
                    verified = True
                    manifest_metrics = m.metrics
                except (ArtifactIntegrityError, OSError, ValueError):
                    verified = False
            summary[child.name] = {
                "active_version": active,
                "verified": verified,
                "versions": versions,
                "metrics": manifest_metrics,
            }
        return summary

    def verify_version(self, name: str, version: str) -> ModelManifest:
        """Verify SHA-256 digests, reject pickle files, and enforce feature schema match."""
        vdir = self._version_dir(name, version)
        if not vdir.is_dir():
            raise ArtifactIntegrityError(f"Model version directory does not exist: {vdir}")

        for item in vdir.iterdir():
            if item.suffix.lower() in _FORBIDDEN_SUFFIXES:
                raise ArtifactIntegrityError(f"Forbidden pickle/joblib artifact detected: {item.name}")

        manifest_path = vdir / "manifest.json"
        if not manifest_path.exists():
            raise ArtifactIntegrityError(f"Missing manifest.json in {vdir}")
        try:
            manifest = ModelManifest.from_dict(json.loads(manifest_path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError) as exc:
            raise ArtifactIntegrityError(f"Corrupted manifest.json in {vdir}: {exc}") from exc

        if manifest.feature_schema_version != FEATURE_SCHEMA_VERSION:
            raise ArtifactIntegrityError(
                f"Feature schema version mismatch: artifact={manifest.feature_schema_version}, "
                f"runtime={FEATURE_SCHEMA_VERSION}"
            )
        if manifest.feature_schema_hash != feature_schema_hash():
            raise ArtifactIntegrityError("Feature schema hash mismatch; retrain required")

        for filename, expected_sha in manifest.files_sha256.items():
            target = vdir / filename
            if not target.exists():
                raise ArtifactIntegrityError(f"Missing artifact file {filename} in {vdir}")
            actual_sha = _sha256_file(target)
            if actual_sha != expected_sha:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for {filename}: expected {expected_sha[:12]}..., got {actual_sha[:12]}..."
                )
        return manifest

    def load(self, name: str, *, version: Optional[str] = None) -> tuple[ModelObject, ModelManifest]:
        """Verify and load a model strictly without pickle."""
        ver = version or self.get_active_version(name)
        if not ver:
            raise FileNotFoundError(f"No active version registered for model {name!r}")
        manifest = self.verify_version(name, ver)
        vdir = self._version_dir(name, ver)

        metadata = json.loads((vdir / "model.json").read_text(encoding="utf-8"))
        with np.load(vdir / "weights.npz", allow_pickle=False) as data:
            arrays = {key: data[key] for key in data.files}

        model_type = metadata.get("model_type")
        if model_type == IsolationForestModel.model_type:
            return IsolationForestModel.from_artifacts(metadata, arrays), manifest
        if model_type == SoftmaxWorkloadModel.model_type:
            return SoftmaxWorkloadModel.from_artifacts(metadata, arrays), manifest
        raise ArtifactIntegrityError(f"Unsupported model_type: {model_type!r}")
