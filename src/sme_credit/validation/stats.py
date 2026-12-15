"""Validation statistics: calibration, skill, thresholds, segments, block bootstrap.

All functions are pure (arrays in, numbers or frames out) and tested on synthetic
data with known answers.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from sme_credit.baseline.metrics import brier, logloss, pr_auc, roc_auc
from sme_credit.modelling.evaluation import fit_logit_line

EPS = 1e-12


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def calibration_in_the_large(y: np.ndarray, p: np.ndarray, iters: int = 50) -> float:
    """Intercept a in logit P(y=1) = a + logit(p), slope fixed at 1 (offset model).

    a = 0: right average level; a < 0: predictions too high. Newton-Raphson on
    the one-parameter Bernoulli log-likelihood (concave, so it converges).
    """
    y = np.asarray(y, dtype=float)
    off = logit(p)
    a = 0.0
    for _ in range(iters):
        q = 1 / (1 + np.exp(-(a + off)))
        g = float(np.sum(y - q))
        h = float(np.sum(q * (1 - q)))
        step = g / max(h, EPS)
        a += step
        if abs(step) < 1e-10:
            break
    return float(a)


def brier_skill(y: np.ndarray, p: np.ndarray, p_ref: np.ndarray | float) -> float:
    """1 - Brier(model) / Brier(reference). > 0: better than the reference."""
    y = np.asarray(y, dtype=float)
    ref = np.broadcast_to(np.asarray(p_ref, dtype=float), y.shape)
    return float(1 - brier(y, p) / max(brier(y, ref), EPS))


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    _, slope = fit_logit_line(logit(p), y)
    obs, pred = float(y.mean()), float(p.mean())
    return {
        "n": int(len(y)),
        "defaults": int(y.sum()),
        "observed_rate": obs,
        "mean_pd": pred,
        "oe_ratio": obs / pred if pred > 0 else np.nan,
        "citl": calibration_in_the_large(y, p),
        "calibration_slope": slope,
        "roc_auc": roc_auc(y, p) if 0 < y.sum() < len(y) else np.nan,
        "pr_auc": pr_auc(y, p) if 0 < y.sum() < len(y) else np.nan,
        "brier": brier(y, p),
        "log_loss": logloss(y, p),
    }


def block_bootstrap(
    y: np.ndarray,
    p: np.ndarray,
    blocks: np.ndarray,
    stat: Callable[[np.ndarray, np.ndarray], dict[str, float]],
    *,
    strata: np.ndarray | None = None,
    replicates: int,
    seed: int,
    level: float = 0.95,
) -> pd.DataFrame:
    """Percentile intervals from resampling whole blocks with replacement.

    Blocks (for example approval months) are drawn with replacement within each
    stratum (for example approval year), so each replicate keeps the stratum mix.
    Loans in a block move together, which preserves within-block correlation that
    a row bootstrap ignores.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    blocks = np.asarray(blocks)
    strata = np.zeros(len(y), dtype=int) if strata is None else np.asarray(strata)
    rng = np.random.default_rng(seed)
    order = np.argsort(blocks, kind="stable")
    _, starts = np.unique(blocks[order], return_index=True)
    members = np.split(order, starts[1:])  # row indices of block j
    block_stratum = strata[order][starts]
    by_stratum = [np.flatnonzero(block_stratum == s) for s in np.unique(block_stratum)]
    draws = []
    for _ in range(replicates):
        chosen = np.concatenate(
            [rng.choice(b, size=len(b), replace=True) for b in by_stratum]
        )
        idx = np.concatenate([members[j] for j in chosen])
        draws.append(stat(y[idx], p[idx]))
    frame = pd.DataFrame(draws)
    lo, hi = (1 - level) / 2, (1 + level) / 2
    return pd.DataFrame(
        {
            "lo": frame.quantile(lo),
            "hi": frame.quantile(hi),
            "sd": frame.std(),
            "replicates": frame.notna().sum(),
            "blocks": len(members),
        }
    )


def _stratified_draw_counts(
    blocks: np.ndarray, strata: np.ndarray | None, replicates: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Block draw counts for stratified resampling with replacement.

    Returns (row_block, counts): row_block[i] is the block index of row i, and
    counts[r, j] is how many times block j is drawn in replicate r. Blocks are
    drawn within each stratum, so every replicate keeps the stratum mix.
    """
    codes, _ = pd.factorize(np.asarray(blocks))
    n_blocks = int(codes.max()) + 1
    if strata is None:
        block_stratum = np.zeros(n_blocks, dtype=int)
    else:
        block_stratum = pd.Series(np.asarray(strata)).groupby(codes).first().to_numpy()
    rng = np.random.default_rng(seed)
    counts = np.zeros((replicates, n_blocks), dtype=np.int64)
    for s in np.unique(block_stratum):
        ids = np.flatnonzero(block_stratum == s)
        draws = rng.choice(ids, size=(replicates, len(ids)), replace=True)
        rows = np.broadcast_to(np.arange(replicates)[:, None], draws.shape)
        np.add.at(counts, (rows, draws), 1)
    return codes, counts


def grouped_rate_interval(
    y: np.ndarray,
    blocks: np.ndarray,
    strata: np.ndarray | None,
    groups: np.ndarray,
    *,
    replicates: int,
    seed: int,
    level: float = 0.95,
) -> pd.DataFrame:
    """Observed rate per group with a cluster-aware (block) bootstrap interval.

    Whole blocks (for example approval months) are resampled within strata
    (for example approval years) and the same resample is used for every group,
    so loans that share an approval month stay together. Rows whose group is
    missing are ignored. Replaces binomial (Wilson) intervals, which assume
    independent loans and are too narrow when loans cluster.
    """
    y = np.asarray(y, dtype=float)
    groups = np.asarray(groups)
    keep = ~pd.isna(groups)
    codes, counts = _stratified_draw_counts(blocks, strata, replicates, seed)
    g_codes, g_levels = pd.factorize(groups[keep])
    b_codes = codes[keep]
    sums = np.zeros((counts.shape[1], len(g_levels)))
    nobs = np.zeros_like(sums)
    np.add.at(sums, (b_codes, g_codes), y[keep])
    np.add.at(nobs, (b_codes, g_codes), 1.0)
    num = counts @ sums
    den = counts @ nobs
    rate = np.where(den > 0, num / np.maximum(den, 1.0), np.nan)
    lo, hi = (1 - level) / 2, (1 + level) / 2
    frame = pd.DataFrame(rate)
    point_n = nobs.sum(axis=0)
    point_d = sums.sum(axis=0)
    return pd.DataFrame(
        {
            "n": point_n.astype(int),
            "defaults": point_d.astype(int),
            "observed_rate": point_d / point_n,
            "block_lo": frame.quantile(lo).to_numpy(),
            "block_hi": frame.quantile(hi).to_numpy(),
            "block_sd": frame.std().to_numpy(),
            "replicates": frame.notna().sum().to_numpy(),
        },
        index=pd.Index(g_levels, name="group"),
    )


def _members(blocks: np.ndarray, strata: np.ndarray | None):
    blocks = np.asarray(blocks)
    strata = np.zeros(len(blocks), dtype=int) if strata is None else np.asarray(strata)
    order = np.argsort(blocks, kind="stable")
    _, starts = np.unique(blocks[order], return_index=True)
    members = np.split(order, starts[1:])
    block_stratum = strata[order][starts]
    by_stratum = [np.flatnonzero(block_stratum == s) for s in np.unique(block_stratum)]
    return members, by_stratum


def refit_calibration_bootstrap(
    raw_fit: np.ndarray,
    y_fit: np.ndarray,
    fit_blocks: np.ndarray,
    fit_strata: np.ndarray,
    raw_eval: np.ndarray,
    y_eval: np.ndarray,
    eval_blocks: np.ndarray,
    eval_strata: np.ndarray | None,
    *,
    method: str,
    metric: Callable[[np.ndarray, np.ndarray], dict[str, float]],
    replicates: int,
    seed: int,
    level: float = 0.95,
    same_sample: bool = False,
) -> pd.DataFrame:
    """Block bootstrap that re-estimates the calibrator in every replicate.

    Fixed-calibrator intervals hold the calibration map at its full-sample fit and
    so understate uncertainty. Here each replicate:
      1. resamples the calibration sample (approval-month blocks within year) and
         refits the calibrator on it;
      2. for an out-of-time window, resamples that window's blocks independently
         and applies the refit calibrator to its raw scores;
      3. for the in-sample validation window (same_sample=True), refits the
         out-of-fold calibration on the resampled sample, as the point estimate does.

    Scope: this covers the calibrator and outcome sampling. It does NOT refit the
    underlying model (LightGBM or logistic), whose estimation uncertainty is not
    quantified here.
    """
    raw_fit = np.asarray(raw_fit, dtype=float)
    y_fit = np.asarray(y_fit, dtype=float)
    raw_eval = np.asarray(raw_eval, dtype=float)
    y_eval = np.asarray(y_eval, dtype=float)
    fit_members, fit_strata_idx = _members(fit_blocks, fit_strata)
    ev_members, ev_strata_idx = _members(eval_blocks, eval_strata)
    rng = np.random.default_rng(seed)

    def resample(members, by_stratum):
        chosen = np.concatenate(
            [rng.choice(b, size=len(b), replace=True) for b in by_stratum]
        )
        return np.concatenate([members[j] for j in chosen])

    from sme_credit.modelling.calibration import Calibrator, out_of_fold

    draws = []
    for _ in range(replicates):
        fi = resample(fit_members, fit_strata_idx)
        if same_sample:
            p = out_of_fold(raw_fit[fi], y_fit[fi], np.asarray(fit_strata)[fi], method)
            draws.append(metric(y_fit[fi], p))
            continue
        cal = Calibrator(method).fit(raw_fit[fi], y_fit[fi])
        ei = resample(ev_members, ev_strata_idx)
        draws.append(metric(y_eval[ei], cal.transform(raw_eval[ei])))
    frame = pd.DataFrame(draws)
    lo, hi = (1 - level) / 2, (1 + level) / 2
    return pd.DataFrame(
        {
            "lo": frame.quantile(lo),
            "hi": frame.quantile(hi),
            "sd": frame.std(),
            "replicates": frame.notna().sum(),
            "blocks": len(ev_members),
        }
    )


def wilson(
    k: np.ndarray, n: np.ndarray, z: float = 1.959964
) -> tuple[np.ndarray, np.ndarray]:
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    phat = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    denom = 1 + z**2 / n
    centre = (phat + z**2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def reliability(
    y: np.ndarray,
    p: np.ndarray,
    bins: int = 10,
    *,
    blocks: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    replicates: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Equal-count bins of predicted PD with observed-rate intervals.

    With blocks (for example approval months), observed_lo/hi is a block bootstrap
    that respects clustering. Without blocks it falls back to Wilson intervals,
    which assume independent loans. The Wilson columns are always included as
    naive_lo/naive_hi and must not be used for inference when loans cluster.
    """
    frame = pd.DataFrame(
        {"y": np.asarray(y, dtype=float), "p": np.asarray(p, dtype=float)}
    )
    frame["bin"] = pd.qcut(frame["p"].rank(method="first"), bins, labels=False)
    out = (
        frame.groupby("bin")
        .agg(
            n=("y", "size"),
            defaults=("y", "sum"),
            mean_pd=("p", "mean"),
            observed=("y", "mean"),
        )
        .reset_index()
    )
    out["naive_lo"], out["naive_hi"] = wilson(out["defaults"], out["n"])
    if blocks is None:
        out["observed_lo"], out["observed_hi"] = out["naive_lo"], out["naive_hi"]
    else:
        g = grouped_rate_interval(
            frame["y"].to_numpy(),
            blocks,
            strata,
            frame["bin"].to_numpy(),
            replicates=replicates,
            seed=seed,
        )
        out["observed_lo"] = g["block_lo"].to_numpy()
        out["observed_hi"] = g["block_hi"].to_numpy()
    out["inside_interval"] = (out["mean_pd"] >= out["observed_lo"]) & (
        out["mean_pd"] <= out["observed_hi"]
    )
    return out


def cutoffs_from_validation(
    p_val: np.ndarray, reject_shares: list[float]
) -> dict[float, float]:
    """Score cut-off that rejects the riskiest share of validation loans."""
    return {s: float(np.quantile(p_val, 1 - s)) for s in reject_shares}


def threshold_table(
    y: np.ndarray, p: np.ndarray, cutoffs: dict[float, float]
) -> pd.DataFrame:
    """Performance of 'reject if PD >= cut-off' with cut-offs fixed on validation."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    base = y.mean()
    rows = []
    for share, c in cutoffs.items():
        rej = p >= c
        tp = float(y[rej].sum())
        rows.append(
            {
                "validation_reject_share": share,
                "cutoff_pd": c,
                "reject_rate": float(rej.mean()),
                "default_capture": tp / max(y.sum(), EPS),
                "precision": tp / max(rej.sum(), 1),
                "lift": (tp / max(rej.sum(), 1)) / base if base > 0 else np.nan,
                "approved_default_rate": float(y[~rej].mean())
                if (~rej).any()
                else np.nan,
                "false_positive_rate": float(
                    (rej & (y == 0)).sum() / max((y == 0).sum(), 1)
                ),
            }
        )
    return pd.DataFrame(rows)


def segment_calibration(
    frame: pd.DataFrame,
    y: np.ndarray,
    p: np.ndarray,
    by: str,
    *,
    min_loans: int,
    min_defaults: int,
    blocks: np.ndarray | None = None,
    strata: np.ndarray | None = None,
    replicates: int = 500,
    seed: int = 0,
) -> pd.DataFrame:
    """Observed vs predicted by segment; small segments are suppressed, not dropped.

    Suppressed rows keep their loan count but no outcome statistics. With blocks,
    observed_lo/hi is a block bootstrap over the full sample (clustering respected);
    Wilson intervals are reported as naive_lo/naive_hi only.
    """
    data = pd.DataFrame({"g": frame[by].astype(str).to_numpy(), "y": y, "p": p})
    grouped = None
    if blocks is not None:
        grouped = grouped_rate_interval(
            data["y"].to_numpy(),
            blocks,
            strata,
            data["g"].to_numpy(),
            replicates=replicates,
            seed=seed,
        )
    rows = []
    for level, part in data.groupby("g", observed=True):
        n, k = len(part), int(part["y"].sum())
        row = {"segment": by, "level": level, "loans": n}
        if n < min_loans or k < min_defaults:
            row["suppressed"] = True
        else:
            m = full_metrics(part["y"].to_numpy(), part["p"].to_numpy())
            lo, hi = wilson(np.array([k]), np.array([n]))
            if grouped is None:
                obs_lo, obs_hi = float(lo[0]), float(hi[0])
            else:
                obs_lo = float(grouped.at[level, "block_lo"])
                obs_hi = float(grouped.at[level, "block_hi"])
            row.update(
                suppressed=False,
                defaults=k,
                observed_rate=m["observed_rate"],
                observed_lo=obs_lo,
                observed_hi=obs_hi,
                naive_lo=float(lo[0]),
                naive_hi=float(hi[0]),
                mean_pd=m["mean_pd"],
                oe_ratio=m["oe_ratio"],
                citl=m["citl"],
                roc_auc=m["roc_auc"],
            )
        rows.append(row)
    return pd.DataFrame(rows)
