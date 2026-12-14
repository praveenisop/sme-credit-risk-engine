"""Baseline logistic regression: pipeline, inference and artifact storage.

Training and inference are separate functions:
- `build_pipeline` makes an unfitted pipeline (preprocessing + logistic regression);
- `predict_proba` only applies a fitted pipeline, after the same `prepare_frame` check.

Artifacts are joblib files. Loading is refused unless the SHA-256 matches the metadata
written beside it and the scikit-learn version matches. Only load artifacts produced by
this project: joblib uses pickle.
"""

from __future__ import annotations

import hashlib
import json
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from sme_credit.baseline.features import (
    FeatureSchema,
    build_preprocessor,
    prepare_frame,
)


@dataclass(frozen=True)
class ModelSpec:
    alpha: float  # regularisation strength; 0 = unpenalised; alpha = 1 / C
    class_weight: str  # "none" or "balanced"

    @property
    def name(self) -> str:
        return f"alpha={self.alpha:g},class_weight={self.class_weight}"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_pipeline(
    schema: FeatureSchema, spec: ModelSpec, *, seed: int, max_iter: int
) -> Pipeline:
    if spec.class_weight not in {"none", "balanced"}:
        raise ValueError(f"unknown class_weight: {spec.class_weight}")
    clf = LogisticRegression(
        alpha=spec.alpha,
        l1_ratio=0.0,  # pure L2 penalty
        class_weight=None if spec.class_weight == "none" else "balanced",
        solver="lbfgs",
        max_iter=max_iter,
        random_state=seed,
    )
    return Pipeline([("preprocess", build_preprocessor(schema)), ("model", clf)])


def fit_pipeline(
    pipeline: Pipeline, schema: FeatureSchema, df: pd.DataFrame, y: np.ndarray
) -> Pipeline:
    """Fit on training rows only. The caller decides which rows are training rows."""
    X = prepare_frame(df, schema)
    pipeline.fit(X, np.asarray(y, dtype=int))
    return pipeline


def predict_proba(
    pipeline: Pipeline, schema: FeatureSchema, df: pd.DataFrame
) -> np.ndarray:
    """Probability of default (class 1) for each row. Inference only; no fitting."""
    X = prepare_frame(df, schema)
    # Unseen levels are expected and counted explicitly by unseen_category_counts.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        return pipeline.predict_proba(X)[:, 1]


def unseen_category_counts(
    pipeline: Pipeline, schema: FeatureSchema, df: pd.DataFrame
) -> dict[str, int]:
    """Rows whose categorical level was not seen in training (encoded as all zeros)."""
    X = prepare_frame(df, schema)
    encoder = pipeline.named_steps["preprocess"].named_transformers_["categorical"]
    levels = encoder.named_steps["onehot"].categories_
    counts: dict[str, int] = {}
    for col, seen in zip(schema.categorical, levels, strict=True):
        values = X[col].fillna("unknown").to_numpy()
        counts[col] = int((~np.isin(values, seen.astype(object))).sum())
    return counts


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_artifact(
    pipeline: Pipeline, schema: FeatureSchema, path: Path, metadata: dict[str, Any]
) -> dict[str, Any]:
    """Write the fitted pipeline and a metadata JSON beside it. Returns the metadata."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "pipeline": pipeline,
        "schema": schema.to_dict(),
        "sklearn_version": sklearn.__version__,
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    joblib.dump(payload, tmp, compress=3)
    tmp.replace(path)
    full = dict(metadata)
    full["artifact"] = path.name
    full["artifact_sha256"] = sha256_file(path)
    full["sklearn_version"] = sklearn.__version__
    meta_path = path.with_suffix(".metadata.json")
    meta_path.write_text(
        json.dumps(full, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return full


def load_artifact(path: Path) -> tuple[Pipeline, FeatureSchema, dict[str, Any]]:
    """Load a fitted pipeline after checking its hash and scikit-learn version."""
    meta_path = path.with_suffix(".metadata.json")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    actual = sha256_file(path)
    if actual != metadata["artifact_sha256"]:
        raise RuntimeError(
            "artifact SHA-256 does not match its metadata; refusing to load"
        )
    payload = joblib.load(path)
    if payload["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"artifact was written by scikit-learn {payload['sklearn_version']}, "
            f"this environment has {sklearn.__version__}"
        )
    schema = FeatureSchema(
        numeric=tuple(payload["schema"]["numeric"]),
        log_numeric=tuple(payload["schema"]["log_numeric"]),
        categorical=tuple(payload["schema"]["categorical"]),
    )
    return payload["pipeline"], schema, metadata
