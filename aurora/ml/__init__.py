"""Local ML feature extraction, pure-NumPy models, safe registry, and training pipeline."""

from aurora.ml.features import (
    FEATURE_NAMES,
    FEATURE_SCHEMA_VERSION,
    extract_feature_vector,
    extract_from_row,
    feature_schema_hash,
)
from aurora.ml.models import IsolationForestModel, SoftmaxWorkloadModel
from aurora.ml.registry import ArtifactIntegrityError, ModelManifest, ModelRegistry
from aurora.ml.training import TrainingReport, train_anomaly_model, train_workload_model

__all__ = [
    "ArtifactIntegrityError",
    "FEATURE_NAMES",
    "FEATURE_SCHEMA_VERSION",
    "IsolationForestModel",
    "ModelManifest",
    "ModelRegistry",
    "SoftmaxWorkloadModel",
    "TrainingReport",
    "extract_feature_vector",
    "extract_from_row",
    "feature_schema_hash",
    "train_anomaly_model",
    "train_workload_model",
]
