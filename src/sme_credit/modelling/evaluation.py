"""Evaluation helpers shared by every model family.

The scoring rules are the baseline ones (``sme_credit.baseline.metrics``). This module
adds a fast two-parameter logistic fit (used for calibration intercept/slope and for
Platt scaling), grouped tables, and population stability (PSI).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sme_credit.baseline.metrics import (
    brier,
    logit,
    logloss,
    pr_auc,
    reliability_table,
    roc_auc,
    row_bootstrap,
)

__all__ = [
    "fit_logit_line",
    "metrics",
    "bootstrap",
    "grouped_metrics",
    "reliability_table",
    "psi",
    "score_psi",
]


def fit_logit_line(
    x: np.ndarray, y: np.ndarray, *, max_iter: int = 100, tol: float = 1e-10
) -> tuple[float, float]:
    """Maximum-likelihood fit of P(y=1) = sigmoid(a + b x) by Newton-Raphson.

    The log-likelihood of a logistic model is concave, so Newton's method converges
    to the unique maximum when it exists. Each step solves H d = g with
    g = X'(y - p) and H = X' W X, W = diag(p (1 - p)).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    X = np.column_stack([np.ones_like(x), x])
    beta = np.array([np.log((y.mean() + 1e-12) / (1 - y.mean() + 1e-12)), 0.0])
    for _ in range(max_iter):
        eta = np.clip(X @ beta, -30, 30)
        p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1 - p)
        g = X.T @ (y - p)
        H = (X * w[:, None]).T @ X
        step = np.linalg.solve(H + 1e-12 * np.eye(2), g)
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    return float(beta[0]), float(beta[1])


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    a, b = fit_logit_line(logit(p), y)
    return {
        "n": int(len(y)),
        "defaults": int(y.sum()),
        "default_rate": float(y.mean()),
        "mean_predicted": float(p.mean()),
        "roc_auc": roc_auc(y, p),
        "pr_auc": pr_auc(y, p),
        "brier": brier(y, p),
        "log_loss": logloss(y, p),
        "calibration_intercept": a,
        "calibration_slope": b,
    }


def bootstrap(
    y: np.ndarray, p: np.ndarray, *, replicates: int, seed: int
) -> dict[str, dict[str, float]]:
    """Row-bootstrap percentile intervals (95%) for every metric."""
    return row_bootstrap(
        np.asarray(y), np.asarray(p), replicates=replicates, seed=seed, metrics=metrics
    )


def grouped_metrics(
    frame: pd.DataFrame, y: np.ndarray, p: np.ndarray, by: str, *, min_rows: int = 500
) -> pd.DataFrame:
    """Metrics per level of ``by``. ROC-AUC only where both classes appear."""
    data = pd.DataFrame({"g": frame[by].to_numpy(), "y": y, "p": p})
    rows = []
    for level, part in data.groupby("g", dropna=False, observed=True):
        n = len(part)
        if n < min_rows:
            continue
        yy, pp = part["y"].to_numpy(), part["p"].to_numpy()
        both = 0 < yy.sum() < n
        rows.append(
            {
                by: level,
                "rows": n,
                "observed_rate": float(yy.mean()),
                "mean_predicted": float(pp.mean()),
                "roc_auc": roc_auc(yy, pp) if both else np.nan,
                "brier": brier(yy, pp),
            }
        )
    return pd.DataFrame(rows)


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-6) -> float:
    """Population stability index between two share vectors over the same bins.

    PSI = sum (a - e) * ln(a / e). Common reading (a convention, not a law):
    < 0.10 stable, 0.10-0.25 moderate shift, > 0.25 large shift.
    """
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def score_psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """PSI of a score using the reference decile edges."""
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(reference, edges)[0]
    a = np.histogram(current, edges)[0]
    return psi(e, a)


def categorical_psi_seen(
    reference: pd.Series, current: pd.Series, eps: float = 1e-6
) -> float:
    """PSI over the levels seen in the reference, with unseen levels reported elsewhere.

    Reference shares e sum to one over the reference levels. Current shares a use all
    current rows as the denominator, so a level that moved into the unseen set lowers
    the seen shares rather than being renormalised away. A level that never appears in
    the reference has no defined PSI term (e = 0); its mass is returned by
    monitoring.unseen_share and reported as its own alert. Seen levels that vanish
    from the current sample use the floor eps.

    This replaces categorical_psi for monitoring. The old function normalises over the
    union of levels, so one unseen level with a 1e-6 reference share can dominate the
    sum (about 0.9 for an 8% new category).
    """
    ref = (
        reference.astype(object)
        .fillna("MISSING")
        .astype(str)
        .value_counts(normalize=True)
    )
    cur_counts = current.astype(object).fillna("MISSING").astype(str).value_counts()
    n_cur = float(cur_counts.sum())
    if n_cur == 0 or ref.empty:
        return float("nan")
    e = np.clip(ref.to_numpy(dtype=float), eps, None)
    a = np.clip(
        cur_counts.reindex(ref.index, fill_value=0).to_numpy(dtype=float) / n_cur,
        eps,
        None,
    )
    return float(np.sum((a - e) * np.log(a / e)))


def categorical_tvd(reference: pd.Series, current: pd.Series) -> float:
    """Total-variation distance between two category mixes: 0.5 * sum |a - e|.

    Bounded in [0, 1] and interpretable as the share of loans whose category would
    have to move to reproduce the reference mix. Unlike PSI it has no log term, so a
    level that vanishes or appears contributes its mass, not an unbounded value. Used
    for structural (data-definition) features, where levels appear and disappear.
    """
    ref = (
        reference.astype(object)
        .fillna("MISSING")
        .astype(str)
        .value_counts(normalize=True)
    )
    cur = (
        current.astype(object)
        .fillna("MISSING")
        .astype(str)
        .value_counts(normalize=True)
    )
    levels = ref.index.union(cur.index)
    e = ref.reindex(levels, fill_value=0.0).to_numpy(dtype=float)
    a = cur.reindex(levels, fill_value=0.0).to_numpy(dtype=float)
    return float(0.5 * np.abs(a - e).sum())


def categorical_psi(reference: pd.Series, current: pd.Series) -> float:
    """Legacy PSI over the union of levels, normalised over that union.

    Kept unchanged so the Phase 3 drift table (reports/phase3/drift_features.csv)
    stays reproducible. It includes the unseen-level floor artefact described in
    categorical_psi_seen; do not use it for monitoring.
    """
    # astype(object) first: a pandas Categorical rejects fill values it does not list.
    ref = reference.astype(object).fillna("MISSING").astype(str).value_counts()
    cur = current.astype(object).fillna("MISSING").astype(str).value_counts()
    levels = ref.index.union(cur.index)
    return psi(ref.reindex(levels, fill_value=0), cur.reindex(levels, fill_value=0))
