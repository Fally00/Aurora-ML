"""Pure-NumPy local ML models (Isolation Forest & Softmax Classifier) with zero pickle."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from aurora.ml.features import FEATURE_NAMES, FEATURE_SCHEMA_VERSION, feature_schema_hash

_EULER_MASCHERONI = 0.5772156649015329


def _average_path_length(n: int) -> float:
    """Average unsuccessful search path length c(n) in a BST (Liu et al., 2008)."""
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    harmonic = math.log(n - 1) + _EULER_MASCHERONI
    return 2.0 * harmonic - (2.0 * (n - 1) / n)


@dataclass
class _TreeArrays:
    feature: np.ndarray    # int32 (-1 for leaf)
    threshold: np.ndarray  # float64
    left: np.ndarray       # int32 (-1 for leaf)
    right: np.ndarray      # int32 (-1 for leaf)
    size: np.ndarray       # int32


def _build_isolation_tree(
    X: np.ndarray,
    max_depth: int,
    rng: np.random.Generator,
) -> _TreeArrays:
    features: list[int] = []
    thresholds: list[float] = []
    lefts: list[int] = []
    rights: list[int] = []
    sizes: list[int] = []

    def build(indices: np.ndarray, depth: int) -> int:
        node_id = len(features)
        n_samples = len(indices)
        features.append(-1)
        thresholds.append(0.0)
        lefts.append(-1)
        rights.append(-1)
        sizes.append(n_samples)

        if depth >= max_depth or n_samples <= 1:
            return node_id

        subset = X[indices]
        col_min = subset.min(axis=0)
        col_max = subset.max(axis=0)
        valid_cols = np.flatnonzero((col_max - col_min) > 1e-12)
        if len(valid_cols) == 0:
            return node_id

        feat = int(rng.choice(valid_cols))
        lo = float(col_min[feat])
        hi = float(col_max[feat])
        thresh = float(rng.uniform(lo, hi))

        col_vals = subset[:, feat]
        left_mask = col_vals < thresh
        left_idx = indices[left_mask]
        right_idx = indices[~left_mask]
        if len(left_idx) == 0 or len(right_idx) == 0:
            return node_id

        features[node_id] = feat
        thresholds[node_id] = thresh
        lefts[node_id] = build(left_idx, depth + 1)
        rights[node_id] = build(right_idx, depth + 1)
        return node_id

    build(np.arange(X.shape[0], dtype=np.int32), 0)
    return _TreeArrays(
        feature=np.asarray(features, dtype=np.int32),
        threshold=np.asarray(thresholds, dtype=np.float64),
        left=np.asarray(lefts, dtype=np.int32),
        right=np.asarray(rights, dtype=np.int32),
        size=np.asarray(sizes, dtype=np.int32),
    )


class IsolationForestModel:
    """Pure-NumPy Isolation Forest serialized solely to JSON + NPZ (no pickle)."""

    model_type = "isolation_forest"

    def __init__(
        self,
        *,
        n_estimators: int = 64,
        max_samples: int = 256,
        seed: int = 42,
        threshold: float = 0.65,
        workload: str = "global",
    ) -> None:
        self.n_estimators = max(8, int(n_estimators))
        self.max_samples = max(16, int(max_samples))
        self.seed = int(seed)
        self.threshold = float(threshold)
        self.workload = workload
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.schema_version: str = FEATURE_SCHEMA_VERSION
        self.schema_hash: str = feature_schema_hash()
        self._trees: list[_TreeArrays] = []
        self._sample_size: int = 0
        self._mean: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self._std: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=np.float64)

    @property
    def is_fitted(self) -> bool:
        return bool(self._trees) and self._sample_size > 1

    def fit(self, X: np.ndarray) -> "IsolationForestModel":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 16:
            raise ValueError(f"IsolationForest requires 2D array with >= 16 rows, got {arr.shape}")
        if arr.shape[1] != len(self.feature_names):
            raise ValueError(f"Expected {len(self.feature_names)} features, got {arr.shape[1]}")

        self._mean = arr.mean(axis=0)
        self._std = np.maximum(arr.std(axis=0), 1e-6)

        n_rows = arr.shape[0]
        self._sample_size = min(self.max_samples, n_rows)
        max_depth = max(1, int(math.ceil(math.log2(max(self._sample_size, 2)))))
        rng = np.random.default_rng(self.seed)

        self._trees = []
        for _ in range(self.n_estimators):
            idx = rng.choice(n_rows, size=self._sample_size, replace=False)
            self._trees.append(_build_isolation_tree(arr[idx], max_depth, rng))
        return self

    def calibrate_threshold(self, X_val: np.ndarray, *, quantile: float = 0.99) -> float:
        """Set anomaly threshold from benign validation score quantile."""
        scores = self.score_samples(X_val)
        q = float(np.quantile(scores, min(max(quantile, 0.5), 0.999)))
        self.threshold = float(min(max(q + 0.03, 0.58), 0.88))
        return self.threshold

    def _path_length_one(self, tree: _TreeArrays, x: np.ndarray) -> tuple[float, list[int]]:
        node = 0
        depth = 0
        used_features: list[int] = []
        while tree.feature[node] != -1:
            feat = int(tree.feature[node])
            used_features.append(feat)
            if x[feat] < tree.threshold[node]:
                node = int(tree.left[node])
            else:
                node = int(tree.right[node])
            depth += 1
        return depth + _average_path_length(int(tree.size[node])), used_features

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        """Compute anomaly scores in [0.0, 1.0]; closer to 1.0 means more anomalous."""
        if not self.is_fitted:
            raise RuntimeError("IsolationForestModel is not fitted")
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        c_n = _average_path_length(self._sample_size)
        if c_n <= 0:
            return np.zeros(arr.shape[0], dtype=np.float64)

        avg_depths = np.zeros(arr.shape[0], dtype=np.float64)
        for i in range(arr.shape[0]):
            row = arr[i]
            total_depth = 0.0
            for tree in self._trees:
                path_len, _ = self._path_length_one(tree, row)
                total_depth += path_len
            avg_depths[i] = total_depth / len(self._trees)

        return np.power(2.0, -avg_depths / c_n)

    def score_one_explain(self, x: Sequence[float] | np.ndarray) -> tuple[float, list[tuple[str, float]]]:
        """Score a single sample and return top contributing features."""
        if not self.is_fitted:
            raise RuntimeError("IsolationForestModel is not fitted")
        vec = np.asarray(x, dtype=np.float64)
        c_n = _average_path_length(self._sample_size)
        if c_n <= 0:
            return 0.0, []

        total_depth = 0.0
        shallow_hits = np.zeros(len(self.feature_names), dtype=np.float64)
        for tree in self._trees:
            path_len, used = self._path_length_one(tree, vec)
            total_depth += path_len
            weight = 1.0 / max(path_len, 1.0)
            for feat in used:
                shallow_hits[feat] += weight

        avg_depth = total_depth / len(self._trees)
        score = float(2.0 ** (-avg_depth / c_n))

        # Combine shallow isolation frequency with standardized magnitude for clear explanations.
        z_abs = np.abs((vec - self._mean) / self._std)
        contrib = shallow_hits * np.minimum(z_abs, 10.0)
        if contrib.sum() <= 0:
            contrib = z_abs
        top_idx = np.argsort(contrib)[::-1][:4]
        top_features = [
            (self.feature_names[int(i)], round(float(z_abs[int(i)]), 2))
            for i in top_idx
            if z_abs[int(i)] > 0.5
        ]
        return score, top_features

    def to_artifacts(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        """Serialize parameters into JSON-safe metadata and NumPy arrays."""
        if not self.is_fitted:
            raise RuntimeError("Cannot serialize an unfitted IsolationForestModel")
        metadata: dict[str, Any] = {
            "model_type": self.model_type,
            "workload": self.workload,
            "n_estimators": len(self._trees),
            "max_samples": self.max_samples,
            "sample_size": self._sample_size,
            "seed": self.seed,
            "threshold": self.threshold,
            "feature_names": list(self.feature_names),
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
        }
        arrays: dict[str, np.ndarray] = {
            "mean": self._mean,
            "std": self._std,
            "tree_offsets": np.cumsum([0] + [len(t.feature) for t in self._trees]).astype(np.int32),
            "feature": np.concatenate([t.feature for t in self._trees]),
            "threshold": np.concatenate([t.threshold for t in self._trees]),
            "left": np.concatenate([t.left for t in self._trees]),
            "right": np.concatenate([t.right for t in self._trees]),
            "size": np.concatenate([t.size for t in self._trees]),
        }
        return metadata, arrays

    @classmethod
    def from_artifacts(
        cls, metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
    ) -> "IsolationForestModel":
        model = cls(
            n_estimators=int(metadata["n_estimators"]),
            max_samples=int(metadata["max_samples"]),
            seed=int(metadata["seed"]),
            threshold=float(metadata["threshold"]),
            workload=str(metadata.get("workload", "global")),
        )
        model.feature_names = tuple(metadata["feature_names"])
        model.schema_version = str(metadata["schema_version"])
        model.schema_hash = str(metadata["schema_hash"])
        model._sample_size = int(metadata["sample_size"])
        model._mean = np.asarray(arrays["mean"], dtype=np.float64)
        model._std = np.asarray(arrays["std"], dtype=np.float64)

        offsets = arrays["tree_offsets"]
        feats = arrays["feature"]
        thresh = arrays["threshold"]
        lefts = arrays["left"]
        rights = arrays["right"]
        sizes = arrays["size"]
        model._trees = [
            _TreeArrays(
                feature=feats[offsets[i] : offsets[i + 1]],
                threshold=thresh[offsets[i] : offsets[i + 1]],
                left=lefts[offsets[i] : offsets[i + 1]],
                right=rights[offsets[i] : offsets[i + 1]],
                size=sizes[offsets[i] : offsets[i + 1]],
            )
            for i in range(len(offsets) - 1)
        ]
        return model


class SoftmaxWorkloadModel:
    """L2-regularized multinomial logistic regression in pure NumPy (zero pickle)."""

    model_type = "softmax_workload"

    def __init__(
        self,
        *,
        classes: Sequence[str] = ("idle", "browsing", "compile", "gaming", "stress"),
        l2_reg: float = 0.05,
        learning_rate: float = 0.15,
        max_iter: int = 300,
        seed: int = 42,
    ) -> None:
        self.classes: tuple[str, ...] = tuple(classes)
        self.l2_reg = float(l2_reg)
        self.learning_rate = float(learning_rate)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.feature_names: tuple[str, ...] = FEATURE_NAMES
        self.schema_version: str = FEATURE_SCHEMA_VERSION
        self.schema_hash: str = feature_schema_hash()
        self._W: Optional[np.ndarray] = None
        self._b: Optional[np.ndarray] = None
        self._mean: np.ndarray = np.zeros(len(FEATURE_NAMES), dtype=np.float64)
        self._std: np.ndarray = np.ones(len(FEATURE_NAMES), dtype=np.float64)

    @property
    def is_fitted(self) -> bool:
        return self._W is not None and self._b is not None

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exps = np.exp(shifted)
        return exps / exps.sum(axis=1, keepdims=True)

    def fit(
        self,
        X: np.ndarray,
        y: Sequence[str],
        *,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[Sequence[str]] = None,
    ) -> "SoftmaxWorkloadModel":
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 10:
            raise ValueError(f"Need >= 10 samples to fit workload model, got {arr.shape}")

        present = sorted(set(y))
        if len(present) < 2:
            raise ValueError(f"Need >= 2 distinct workload classes, got {present}")
        self.classes = tuple(present)
        class_to_idx = {c: i for i, c in enumerate(self.classes)}
        y_idx = np.asarray([class_to_idx[label] for label in y], dtype=np.int32)

        self._mean = arr.mean(axis=0)
        self._std = np.maximum(arr.std(axis=0), 1e-6)
        Xn = (arr - self._mean) / self._std

        n_samples, n_features = Xn.shape
        n_classes = len(self.classes)

        # Inverse-frequency class weights for imbalanced host recordings.
        counts = np.bincount(y_idx, minlength=n_classes).astype(np.float64)
        class_weights = n_samples / (n_classes * np.maximum(counts, 1.0))
        sample_weights = class_weights[y_idx]
        sample_weights /= sample_weights.sum()

        Y_onehot = np.zeros((n_samples, n_classes), dtype=np.float64)
        Y_onehot[np.arange(n_samples), y_idx] = 1.0

        W = np.zeros((n_features, n_classes), dtype=np.float64)
        b = np.zeros(n_classes, dtype=np.float64)
        best_W = W.copy()
        best_b = b.copy()
        best_val_loss = float("inf")

        val_Xn: Optional[np.ndarray] = None
        val_idx: Optional[np.ndarray] = None
        if X_val is not None and y_val is not None and len(y_val) > 0:
            mask = [lbl in class_to_idx for lbl in y_val]
            if any(mask):
                val_Xn = (np.asarray(X_val, dtype=np.float64)[mask] - self._mean) / self._std
                val_idx = np.asarray(
                    [class_to_idx[lbl] for lbl, ok in zip(y_val, mask, strict=True) if ok],
                    dtype=np.int32,
                )

        for _ in range(self.max_iter):
            probs = self._softmax(Xn @ W + b)
            diff = (probs - Y_onehot) * sample_weights[:, None]
            grad_W = Xn.T @ diff + self.l2_reg * W
            grad_b = diff.sum(axis=0)
            W -= self.learning_rate * grad_W
            b -= self.learning_rate * grad_b

            if val_Xn is not None and val_idx is not None:
                val_probs = np.clip(self._softmax(val_Xn @ W + b), 1e-12, 1.0)
                val_loss = float(-np.mean(np.log(val_probs[np.arange(len(val_idx)), val_idx])))
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_W = W.copy()
                    best_b = b.copy()

        self._W = best_W if val_Xn is not None else W
        self._b = best_b if val_Xn is not None else b
        return self

    def predict_proba(self, feature_vector: Sequence[float]) -> dict[str, float]:
        if not self.is_fitted or self._W is None or self._b is None:
            raise RuntimeError("SoftmaxWorkloadModel is not fitted")
        vec = np.asarray(feature_vector, dtype=np.float64).reshape(1, -1)
        xn = (vec - self._mean) / self._std
        probs = self._softmax(xn @ self._W + self._b)[0]
        return {label: float(probs[i]) for i, label in enumerate(self.classes)}

    def predict_batch(self, X: np.ndarray) -> list[str]:
        if not self.is_fitted or self._W is None or self._b is None:
            raise RuntimeError("SoftmaxWorkloadModel is not fitted")
        arr = np.asarray(X, dtype=np.float64)
        xn = (arr - self._mean) / self._std
        probs = self._softmax(xn @ self._W + self._b)
        indices = np.argmax(probs, axis=1)
        return [self.classes[int(i)] for i in indices]

    def to_artifacts(self) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
        if not self.is_fitted or self._W is None or self._b is None:
            raise RuntimeError("Cannot serialize unfitted SoftmaxWorkloadModel")
        metadata: dict[str, Any] = {
            "model_type": self.model_type,
            "classes": list(self.classes),
            "l2_reg": self.l2_reg,
            "learning_rate": self.learning_rate,
            "max_iter": self.max_iter,
            "seed": self.seed,
            "feature_names": list(self.feature_names),
            "schema_version": self.schema_version,
            "schema_hash": self.schema_hash,
        }
        arrays = {
            "W": self._W,
            "b": self._b,
            "mean": self._mean,
            "std": self._std,
        }
        return metadata, arrays

    @classmethod
    def from_artifacts(
        cls, metadata: Mapping[str, Any], arrays: Mapping[str, np.ndarray]
    ) -> "SoftmaxWorkloadModel":
        model = cls(
            classes=tuple(metadata["classes"]),
            l2_reg=float(metadata.get("l2_reg", 0.05)),
            learning_rate=float(metadata.get("learning_rate", 0.15)),
            max_iter=int(metadata.get("max_iter", 300)),
            seed=int(metadata.get("seed", 42)),
        )
        model.feature_names = tuple(metadata["feature_names"])
        model.schema_version = str(metadata["schema_version"])
        model.schema_hash = str(metadata["schema_hash"])
        model._W = np.asarray(arrays["W"], dtype=np.float64)
        model._b = np.asarray(arrays["b"], dtype=np.float64)
        model._mean = np.asarray(arrays["mean"], dtype=np.float64)
        model._std = np.asarray(arrays["std"], dtype=np.float64)
        return model
