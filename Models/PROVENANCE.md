# Model artifact provenance

## Legacy SIT-Py pickles (removed from Git tracking)

These six files were committed in `7323052` (2026-11-28 21:16). The code that loaded
them was deleted 11 minutes earlier in `ec76e58` ("Remove unreachable legacy ML modules":
`Core/anomaly.py`, `Core/classifier.py`, `Core/predictor.py`, `Core/base_model.py`,
`pipeline/retrain.py`, `Data/build_datasets.py`, and related files).

I checked them by statically disassembling the pickle opcodes (`pickletools`). The files
were never unpickled. Findings:

| File | Size | SHA-256 | Contents |
|---|---|---|---|
| anomaly_model.pkl | 845,723 | `bed6465b98678b82ff0baea2ee6d1fa503bf4d55e5e109f9a4cc8c203d211420` | sklearn `Pipeline(ColumnTransformer(SimpleImputer, StandardScaler, OneHotEncoder), …)`, sklearn **1.8.0** |
| classifier_model.pkl | 44,069,273 | `b90fcada27f3e06627de16adeee39c63273432580db8691a987012b1f07232dd` | joblib-compressed sklearn estimator |
| classifier_scaler.pkl | 679 | `d9c97ebc65e68e961a33539dc052088c6d70d648fd7138ba2467448862223c9d` | joblib sklearn scaler |
| classifier_target_encoder.pkl | 455 | `acb13d5184631e1992268a11766dc61ab29bc05c58b6196cbb076482023723b2` | joblib label encoder |
| predictor_model.pkl | 39,499,713 | `ee683873ff6d025f64cfd54fc4131b83ce8c3f1955a4d82f48d2b42a52eed3ce` | joblib-compressed sklearn regressor |
| predictor_scaler.pkl | 879 | `ac0f5636e3a8675acb3d697707a12ed003c01823e3311ecfd4b181befd008655` | joblib sklearn scaler |

### Conclusion: obsolete, not loaded, not reproducible
- No code in the tree references them. Their loaders were deleted.
- They target the v1 feature set (`cpu_pct, ram_pct, bandwidth_kbps, packet_rate_pps,
  protocol`). Collector v2 does not produce `protocol`.
- They were built with scikit-learn 1.8.0, but the repository pinned 1.5.1. They cannot be
  loaded reliably in the pinned environment.
- No training script, dataset manifest, or evaluation report for them remains in the
  repository.
- Pickle/joblib deserialization executes arbitrary code. Aurora never loads these formats.

The six legacy `.pkl` files were removed from Git tracking and subsequently deleted from
the local workspace (the SHA-256 digests above remain here as an audit record). They still
exist in prior Git history; purging them from history requires a coordinated
`git filter-repo` rewrite and force-push by the repository owner.

## Current model artifacts

Models are produced locally by `python -m aurora train …` into the runtime registry
(`<DATA_DIR>/models/<name>/<version>/`). Each version contains:

- `model.json`: hyperparameters, feature schema version, and feature names.
- `weights.npz`: numeric arrays, loaded with `numpy.load(..., allow_pickle=False)`.
- `manifest.json`: SHA-256 of every file, training data fingerprint, split policy,
  metrics, seed, code revision, and creation time.

The registry refuses to load a version whose file hashes do not match its manifest.
`aurora models rollback <name>` re-activates the previous verified version. Distribute
trained models as release assets together with their manifests, never as Git blobs.
