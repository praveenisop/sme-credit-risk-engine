"""Evaluation metrics for predicted default probabilities. Pure functions, no fitting.

Discrimination: ROC-AUC, PR-AUC (average precision).
Probability quality: Brier score, log loss, calibration intercept and slope,
reliability table (quantile bins with Wilson intervals).
Decision: a threshold chosen on validation (Youden's J), then the confusion matrix,
precision, recall and specificity at that threshold.
Uncertainty: row bootstrap and cohort (approval-year) bootstrap.

Definitions are in docs/phase2_baseline_teaching.md.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)

from sme_credit.sample import wilson

_EPS = 1e-12


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(roc_auc_score(y, p))


def pr_auc(y: np.ndarray, p: np.ndarray) -> float:
    return float(average_precision_score(y, p))


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(brier_score_loss(y, p))


def logloss(y: np.ndarray, p: np.ndarray) -> float:
    return float(log_loss(y, np.clip(p, _EPS, 1 - _EPS), labels=[0, 1]))


def calibration_intercept_slope(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Recalibration regression: y ~ intercept + slope * logit(p), unpenalised.

    Perfect calibration gives intercept 0 and slope 1. Intercept < 0 means the model
    predicts too high on average ("calibration-in-the-large"). Slope < 1 means the
    predictions are too spread out (overconfident). This is a diagnostic only. It is
    not used to recalibrate anything in Phase 2.
    """
    z = logit(p).reshape(-1, 1)
    model = LogisticRegression(alpha=0.0, max_iter=1000, tol=1e-8)
    model.fit(z, np.asarray(y, dtype=int))
    return float(model.intercept_[0]), float(model.coef_[0, 0])


def youden_threshold(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """Threshold maximising sensitivity + specificity - 1 (Youden's J).

    Use on validation only.
    """
    fpr, tpr, thresholds = roc_curve(y, p)
    j = tpr - fpr
    i = int(np.argmax(j))
    return {
        "threshold": float(thresholds[i]),
        "youden_j": float(j[i]),
        "tpr": float(tpr[i]),
        "fpr": float(fpr[i]),
    }


def confusion_at(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float]:
    """Predicted default when p >= threshold."""
    y = np.asarray(y, dtype=int)
    pred = np.asarray(p) >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))

    def ratio(a: int, b: int) -> float | None:
        return float(a / b) if b else None

    return {
        "threshold": float(threshold),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": ratio(tp, tp + fp),
        "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp),
        "flagged_share": ratio(tp + fp, len(y)),
    }


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Quantile bins of predicted probability: mean prediction vs observed rate."""
    frame = pd.DataFrame(
        {"y": np.asarray(y, dtype=int), "p": np.asarray(p, dtype=float)}
    )
    frame["bin"] = pd.qcut(frame["p"], q=bins, duplicates="drop")
    rows = []
    for interval, g in frame.groupby("bin", observed=True):
        n = len(g)
        k = int(g["y"].sum())
        lo, hi = wilson(k, n)
        rows.append(
            {
                "bin": str(interval),
                "n": n,
                "mean_predicted": float(g["p"].mean()),
                "observed_rate": k / n,
                "observed_lo": lo,
                "observed_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def discrimination_and_quality(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    intercept, slope = calibration_intercept_slope(y, p)
    return {
        "n": int(len(y)),
        "defaults": int(np.sum(y)),
        "default_rate": float(np.mean(y)),
        "mean_predicted": float(np.mean(p)),
        "roc_auc": roc_auc(y, p),
        "pr_auc": pr_auc(y, p),
        "brier": brier(y, p),
        "log_loss": logloss(y, p),
        "calibration_intercept": intercept,
        "calibration_slope": slope,
    }


MetricFn = Callable[[np.ndarray, np.ndarray], dict[str, float]]


def row_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    *,
    replicates: int,
    seed: int,
    metrics: MetricFn = discrimination_and_quality,
) -> dict[str, dict[str, float]]:
    """Resample rows with replacement.

    Ignores dependence between loans in one approval year.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    draws: list[dict[str, float]] = []
    for _ in range(replicates):
        idx = rng.integers(0, n, size=n)
        yy = y[idx]
        if yy.min() == yy.max():  # both classes needed for ROC-AUC
            continue
        draws.append(metrics(yy, p[idx]))
    return _interval_summary(draws)


def cohort_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    cohort: np.ndarray,
    *,
    replicates: int,
    seed: int,
    metrics: MetricFn = discrimination_and_quality,
) -> dict[str, dict[str, float]]:
    """Resample whole approval-year cohorts with replacement.

    Keeps within-cohort structure.
    """
    rng = np.random.default_rng(seed)
    labels = np.unique(cohort)
    index_of = {c: np.flatnonzero(cohort == c) for c in labels}
    draws: list[dict[str, float]] = []
    for _ in range(replicates):
        chosen = rng.choice(labels, size=len(labels), replace=True)
        idx = np.concatenate([index_of[c] for c in chosen])
        yy = y[idx]
        if yy.min() == yy.max():
            continue
        draws.append(metrics(yy, p[idx]))
    return _interval_summary(draws)


def _interval_summary(draws: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    if not draws:
        raise ValueError("no valid bootstrap replicates")
    out: dict[str, dict[str, float]] = {}
    for key in draws[0]:
        if key in {"n", "defaults"}:
            continue
        values = np.array([d[key] for d in draws], dtype=float)
        lo, hi = np.percentile(values, [2.5, 97.5])
        out[key] = {"lo": float(lo), "hi": float(hi), "valid_replicates": len(values)}
    return out
