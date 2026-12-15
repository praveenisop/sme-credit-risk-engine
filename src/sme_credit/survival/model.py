"""Discrete-time competing-risks regression (multinomial logit on loan-years).

For loan i in interval k, the outcome is none (0), default (1) or repayment (2):
    P(outcome = j | at risk in k, x) = exp(a_jk + x'b_j) / sum_m exp(a_mk + x'b_m),
with "none" as the reference. a_jk are duration effects (one per interval and
event type: the baseline hazards), b_j are covariate effects per event type. The
two cause-specific hazards are h_d(k|x) and h_r(k|x); cumulative PD over H years
is the cumulative incidence
    F_d(H|x) = sum_{k<=H} S(k-1|x) h_d(k|x),  S(k|x) = prod_{j<=k} (1 - h_d - h_r).

Covariates go through the same cleaning and preprocessing as the Stage 3 models
(``prepare_frame`` and ``build_preprocessor``): log amounts, scaled; one-hot
categoricals with an unseen level encoded as all zeros (the reference level).
L2-regularised (penalty strength alpha = 1 / C). Covariate effects are constant
over duration (proportional odds per cause), an assumption stated in
docs/survival_analysis.md.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression

from sme_credit.baseline.features import (
    FeatureSchema,
    build_preprocessor,
    prepare_frame,
)
from sme_credit.survival.events import DEFAULT, REPAY


@dataclass
class HazardModel:
    schema: FeatureSchema
    max_years: int
    alpha: float = 1.0
    seed: int = 42
    max_iter: int = 1000
    pre_: Any = field(default=None, repr=False)
    clf_: LogisticRegression | None = field(default=None, repr=False)
    classes_: list[int] = field(default_factory=list)

    def _x(self, loans: pd.DataFrame, fit: bool = False):
        frame = prepare_frame(loans, self.schema)
        if fit:
            self.pre_ = build_preprocessor(self.schema).fit(frame)
        with warnings.catch_warnings():
            # Unseen categories are expected out of time; they map to the reference.
            warnings.simplefilter("ignore", UserWarning)
            return sparse.csr_matrix(self.pre_.transform(frame))

    def _design(self, x_loans, loan_idx: np.ndarray, k: np.ndarray):
        dur = sparse.csr_matrix(
            (np.ones(len(k)), (np.arange(len(k)), k - 1)),
            shape=(len(k), self.max_years),
        )
        return sparse.hstack([dur, x_loans[loan_idx]]).tocsr()

    def fit(self, loans: pd.DataFrame, pp: pd.DataFrame) -> HazardModel:
        """Fit on ``loans`` (features) and ``pp`` (person-period: loan, k, outcome)."""
        x = self._x(loans, fit=True)
        X = self._design(x, pp["loan"].to_numpy(), pp["k"].to_numpy())
        self.clf_ = LogisticRegression(
            alpha=self.alpha,
            max_iter=self.max_iter,
            fit_intercept=False,
            random_state=self.seed,
        ).fit(X, pp["outcome"].to_numpy())
        self.classes_ = [int(c) for c in self.clf_.classes_]
        return self

    @property
    def converged(self) -> bool:
        return bool(self.clf_.n_iter_.max() < self.max_iter)

    def hazards(self, loans: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Default and repayment hazards, each of shape (loans, max_years)."""
        x = self._x(loans)
        n = x.shape[0]
        hd = np.zeros((n, self.max_years))
        hr = np.zeros((n, self.max_years))
        col = {c: i for i, c in enumerate(self.classes_)}
        for k in range(1, self.max_years + 1):
            proba = self.clf_.predict_proba(
                self._design(x, np.arange(n), np.full(n, k))
            )
            if DEFAULT in col:
                hd[:, k - 1] = proba[:, col[DEFAULT]]
            if REPAY in col:
                hr[:, k - 1] = proba[:, col[REPAY]]
        return hd, hr

    def cumulative_incidence(
        self, loans: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """F_d and F_r per loan for horizons 1..max_years, shape (loans, max_years)."""
        hd, hr = self.hazards(loans)
        return cif_from_hazards(hd, hr)

    def predict_proba(self, loans: pd.DataFrame, horizon: int = 5) -> np.ndarray:
        """Cumulative PD over ``horizon`` years (default: the label horizon, 5)."""
        if not 1 <= horizon <= self.max_years:
            raise ValueError(f"horizon must be in 1..{self.max_years}")
        return self.cumulative_incidence(loans)[0][:, horizon - 1]


def cif_from_hazards(hd: np.ndarray, hr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    surv = np.cumprod(1 - hd - hr, axis=1)
    prev = np.hstack([np.ones((hd.shape[0], 1)), surv[:, :-1]])
    return np.cumsum(prev * hd, axis=1), np.cumsum(prev * hr, axis=1)
