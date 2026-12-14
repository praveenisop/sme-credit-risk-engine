"""Model families behind one small interface.

Every model exposes:
- ``fit(df, y)``: training rows only; the caller chooses them.
- ``predict_proba(df)``: probability of default (class 1) per row.
- ``contributions(df)``: per-feature additive contributions on the log-odds scale,
  plus a ``base`` column. For each row, ``base + sum(features)`` equals the model's
  log-odds. For logistic regression these are exact linear terms. For LightGBM they
  are TreeSHAP values computed by LightGBM itself (``pred_contrib=True``).

Inputs go through ``prepare_frame`` for every family, so the same validation rules
(missing columns, negative or infinite amounts) apply in training and inference.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from sme_credit.baseline.features import UNKNOWN, FeatureSchema, prepare_frame
from sme_credit.baseline.model import ModelSpec, build_pipeline, fit_pipeline
from sme_credit.baseline.model import predict_proba as _lr_predict


def _original_feature(name: str, schema: FeatureSchema) -> str:
    rest = name.split("__", 1)[1] if "__" in name else name
    cols = list(schema.numeric) + list(schema.categorical)
    matches = [c for c in cols if rest == c or rest.startswith(c + "_")]
    return max(matches, key=len) if matches else rest


@dataclass
class LogisticModel:
    """L2-regularised logistic regression (alpha = 0 is unpenalised)."""

    schema: FeatureSchema
    alpha: float
    seed: int = 42
    max_iter: int = 2000
    family: str = "logistic"
    pipeline_: Any = field(default=None, repr=False)

    @property
    def params(self) -> dict[str, Any]:
        return {"alpha": self.alpha}

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> LogisticModel:
        spec = ModelSpec(alpha=self.alpha, class_weight="none")
        self.pipeline_ = build_pipeline(
            self.schema, spec, seed=self.seed, max_iter=self.max_iter
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit_pipeline(self.pipeline_, self.schema, df, y)
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return _lr_predict(self.pipeline_, self.schema, df)

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        pre = self.pipeline_.named_steps["preprocess"]
        clf = self.pipeline_.named_steps["model"]
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Found unknown categories")
            Z = pre.transform(prepare_frame(df, self.schema))
        Z = np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=float)
        terms = Z * clf.coef_.ravel()
        groups = np.array(
            [_original_feature(n, self.schema) for n in pre.get_feature_names_out()]
        )
        out = pd.DataFrame(index=df.index)
        for g in self.schema.columns:
            out[g] = terms[:, groups == g].sum(axis=1)
        out["base"] = float(clf.intercept_[0])
        return out


@dataclass
class LightGBMModel:
    """Gradient-boosted trees with native categorical handling.

    Categories are fixed from the training rows. A level not seen in training is
    passed as missing, so LightGBM routes it down its learned missing-value branch.
    Amounts are used untransformed: trees are invariant to monotone transforms.
    """

    schema: FeatureSchema
    learning_rate: float = 0.05
    n_estimators: int = 300
    num_leaves: int = 15
    min_child_samples: int = 500
    reg_lambda: float = 0.0
    seed: int = 42
    n_jobs: int = 4
    family: str = "lightgbm"
    categories_: dict[str, list[str]] = field(default_factory=dict, repr=False)
    booster_: Any = field(default=None, repr=False)

    @property
    def params(self) -> dict[str, Any]:
        return {
            "learning_rate": self.learning_rate,
            "n_estimators": self.n_estimators,
            "num_leaves": self.num_leaves,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
        }

    def _frame(self, df: pd.DataFrame) -> pd.DataFrame:
        X = prepare_frame(df, self.schema)
        for c in self.schema.categorical:
            values = X[c].fillna(UNKNOWN).astype(str)
            cats = self.categories_[c]
            # Unseen levels become missing explicitly (pandas will refuse them later).
            values = values.where(values.isin(cats))
            X[c] = pd.Categorical(values, categories=cats)
        return X[list(self.schema.columns)]

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> LightGBMModel:
        raw = prepare_frame(df, self.schema)
        self.categories_ = {
            c: sorted(raw[c].fillna(UNKNOWN).astype(str).unique().tolist())
            for c in self.schema.categorical
        }
        self.booster_ = lgb.LGBMClassifier(
            objective="binary",
            random_state=self.seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=self.n_jobs,
            verbose=-1,
            subsample=1.0,
            colsample_bytree=1.0,
            **self.params,
        )
        self.booster_.fit(self._frame(df), np.asarray(y, dtype=int))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.booster_.predict_proba(self._frame(df))[:, 1]

    def contributions(self, df: pd.DataFrame) -> pd.DataFrame:
        values = self.booster_.predict(self._frame(df), pred_contrib=True)
        cols = list(self.schema.columns) + ["base"]
        return pd.DataFrame(values, index=df.index, columns=cols)

    def unseen_counts(self, df: pd.DataFrame) -> dict[str, int]:
        X = prepare_frame(df, self.schema)
        return {
            c: int((~X[c].fillna(UNKNOWN).astype(str).isin(self.categories_[c])).sum())
            for c in self.schema.categorical
        }


def build_model(family: str, schema: FeatureSchema, params: dict[str, Any], seed: int):
    if family == "logistic":
        return LogisticModel(schema=schema, seed=seed, **params)
    if family == "lightgbm":
        return LightGBMModel(schema=schema, seed=seed, **params)
    raise ValueError(f"unknown model family: {family}")
