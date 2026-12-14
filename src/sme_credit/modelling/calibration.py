"""Post-hoc probability calibration fitted on validation data only.

Methods:
- ``none``: the model's own probabilities.
- ``platt``: P = sigmoid(a + b * logit(p)). Two parameters, so it cannot overfit
  much; it fixes a wrong level (a) and a wrong spread (b).
- ``isotonic``: a non-decreasing step function of p, fitted by pool-adjacent-
  violators. Flexible, so it needs more data and can overfit small samples.

Selection: leave-one-approval-year-out within the validation window. For each year,
a calibrator is fitted on the other years and applied to that year. The method with
the lowest out-of-fold log loss is chosen, then refitted on all validation rows.
The primary test window is never used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.isotonic import IsotonicRegression

from sme_credit.baseline.metrics import logit, logloss
from sme_credit.modelling.evaluation import fit_logit_line

EPS = (
    1e-4  # probability floor/ceiling for isotonic outputs (log loss is unbounded at 0)
)


@dataclass
class Calibrator:
    method: str
    params_: dict[str, Any] = field(default_factory=dict)
    iso_: Any = field(default=None, repr=False)

    def fit(self, p: np.ndarray, y: np.ndarray) -> Calibrator:
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=float)
        if self.method == "none":
            self.params_ = {}
        elif self.method == "platt":
            a, b = fit_logit_line(logit(p), y)
            self.params_ = {"a": a, "b": b}
        elif self.method == "isotonic":
            self.iso_ = IsotonicRegression(
                y_min=EPS, y_max=1 - EPS, out_of_bounds="clip", increasing=True
            ).fit(p, y)
            self.params_ = {"breakpoints": int(len(self.iso_.X_thresholds_))}
        else:
            raise ValueError(f"unknown calibration method: {self.method}")
        return self

    def transform(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "none":
            return p
        if self.method == "platt":
            z = self.params_["a"] + self.params_["b"] * logit(p)
            return 1.0 / (1.0 + np.exp(-z))
        return np.clip(self.iso_.predict(p), EPS, 1 - EPS)


def out_of_fold(p: np.ndarray, y: np.ndarray, groups: np.ndarray, method: str):
    """Calibrated predictions; each group scored by a calibrator fit without it."""
    out = np.empty(len(p), dtype=float)
    for g in np.unique(groups):
        hold = groups == g
        cal = Calibrator(method).fit(p[~hold], y[~hold])
        out[hold] = cal.transform(p[hold])
    return out


def select_calibration(
    p: np.ndarray, y: np.ndarray, groups: np.ndarray, methods: list[str]
) -> dict[str, Any]:
    """Out-of-fold log loss per method, the chosen method and its refit."""
    if len(np.unique(groups)) < 2:
        raise ValueError("calibration selection needs at least two groups")
    scores = {m: logloss(y, out_of_fold(p, y, groups, m)) for m in methods}
    chosen = min(scores, key=scores.get)
    return {
        "oof_log_loss": scores,
        "chosen": chosen,
        "calibrator": Calibrator(chosen).fit(p, y),
    }
