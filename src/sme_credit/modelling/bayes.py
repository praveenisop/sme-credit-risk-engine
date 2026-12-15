"""Bayesian hierarchical logistic regression (PyMC), a challenger with uncertainty.

    uv run --locked --extra bayes python -m sme_credit.modelling.bayes

Model (for loan i in state s):
    logit P(default_i) = alpha + x_i' beta + u_s,     u_s = sigma * z_s
    alpha ~ Normal(-2.5, 1.5)      beta_j ~ Normal(0, prior_beta)
    sigma ~ HalfNormal(prior_sigma) z_s ~ Normal(0, 1)        (non-centred)

x_i holds banded versions of the same approval-time inputs as the other models
(amount quintile, guarantee-share tertile, business type, revolver,
franchise status, processing method). State enters as a partially pooled intercept:
small states borrow strength from the national level instead of getting a noisy
fixed effect (contrast the unpenalised v1 fit, where state indicators were unstable).

Exact aggregation: every loan in a cell (same state and same bands) shares the same
linear predictor, so the Bernoulli likelihood over loans equals a Binomial likelihood
over cells: prod_i p^y_i (1-p)^(1-y_i) = prod_cells p^k (1-p)^(n-k). No approximation.

A state not seen in training receives u ~ Normal(0, sigma) in the posterior predictive,
which widens its interval instead of pretending it is average with certainty.
Training window: FY1991-2003 (the primary window). Selection metrics: validation only.
"""

from __future__ import annotations

import json
import time
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.features import UNKNOWN
from sme_credit.disclosure import suppress_small_cells

FACTORS = [
    "size_band",
    "guarantee_band",
    "BusinessType",
    "RevolverStatus",
    "FranchiseStatus",
    "ProcessingMethod",
]
GROUP = "BorrState"
TOP_PROCESSING = 6


def _clean(s: pd.Series) -> pd.Series:
    out = s.astype(object).where(s.notna(), UNKNOWN).astype(str).str.strip()
    return out.where(out != "", UNKNOWN)


@dataclass
class Bands:
    """Band edges and factor levels, fixed from the training rows."""

    size_edges: list[float] = field(default_factory=list)
    guarantee_edges: list[float] = field(default_factory=list)
    processing_levels: list[str] = field(default_factory=list)
    levels: dict[str, list[str]] = field(default_factory=dict)
    states: list[str] = field(default_factory=list)

    @classmethod
    def fit(cls, train: pd.DataFrame) -> Bands:
        b = cls()
        q = np.quantile(train["GrossApproval"], [0.2, 0.4, 0.6, 0.8])
        b.size_edges = [-np.inf, *q.tolist(), np.inf]
        share = train["SBAGuaranteedApproval"] / train["GrossApproval"].where(
            train["GrossApproval"] > 0
        )
        g = np.nanquantile(share, [1 / 3, 2 / 3])
        b.guarantee_edges = [-np.inf, *g.tolist(), np.inf]
        b.processing_levels = (
            _clean(train["ProcessingMethod"])
            .value_counts()
            .index[:TOP_PROCESSING]
            .tolist()
        )
        banded = b.transform(train)
        b.levels = {f: sorted(banded[f].unique().tolist()) for f in FACTORS}
        b.states = sorted(banded[GROUP].unique().tolist())
        return b

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["size_band"] = pd.cut(
            df["GrossApproval"], self.size_edges, labels=False
        ).astype(str)
        share = df["SBAGuaranteedApproval"] / df["GrossApproval"].where(
            df["GrossApproval"] > 0
        )
        out["guarantee_band"] = pd.cut(
            share, self.guarantee_edges, labels=False
        ).astype(str)
        for c in ("BusinessType", "RevolverStatus", "FranchiseStatus"):
            out[c] = _clean(df[c])
        pm = _clean(df["ProcessingMethod"])
        out["ProcessingMethod"] = pm.where(pm.isin(self.processing_levels), "other")
        out[GROUP] = _clean(df[GROUP])
        return out

    def design(self, banded: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
        """One-hot, first training level as reference; unseen levels -> zeros."""
        cols, names = [], []
        for f in FACTORS:
            for level in self.levels[f][1:]:
                cols.append((banded[f].to_numpy() == level).astype(float))
                names.append(f"{f}={level}")
        return np.column_stack(cols), names

    def state_index(self, banded: pd.DataFrame) -> np.ndarray:
        """Index into the training states; -1 for a state not seen in training."""
        lookup = {s: i for i, s in enumerate(self.states)}
        return banded[GROUP].map(lookup).fillna(-1).astype(int).to_numpy()


def aggregate(banded: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
    """Cells with loan count n and default count k (sums equal rows and defaults)."""
    frame = banded[FACTORS + [GROUP]].copy()
    frame["y"] = np.asarray(y, dtype=int)
    cells = (
        frame.groupby(FACTORS + [GROUP], observed=True)["y"]
        .agg(n="size", k="sum")
        .reset_index()
    )
    return cells


def fit(
    cells: pd.DataFrame,
    bands: Bands,
    *,
    prior_beta: float,
    prior_sigma: float,
    draws: int,
    tune: int,
    chains: int,
    seed: int,
    target_accept: float = 0.9,
):
    import pymc as pm

    X, names = bands.design(cells)
    s_idx = bands.state_index(cells)
    if (s_idx < 0).any():
        raise ValueError("training cells must only contain training states")
    coords = {"coef": names, "state": bands.states}
    with pm.Model(coords=coords) as model:
        alpha = pm.Normal("alpha", -2.5, 1.5)
        beta = pm.Normal("beta", 0.0, prior_beta, dims="coef")
        sigma = pm.HalfNormal("sigma", prior_sigma)
        z = pm.Normal("z", 0.0, 1.0, dims="state")
        u = pm.Deterministic("u", sigma * z, dims="state")
        eta = alpha + pm.math.dot(X, beta) + u[s_idx]
        pm.Binomial(
            "k", n=cells["n"].to_numpy(), logit_p=eta, observed=cells["k"].to_numpy()
        )
        idata = pm.sample(
            draws=draws,
            tune=tune,
            chains=chains,
            cores=chains,
            random_seed=seed,
            progressbar=False,
            target_accept=target_accept,
        )
    return model, idata


def _dataset(node):
    """PyMC >= 6 returns an xarray DataTree; older versions a Dataset."""
    return node.to_dataset() if hasattr(node, "to_dataset") else node


def diagnostics(idata) -> dict[str, float]:
    import arviz as az

    summ = az.summary(
        idata, var_names=["alpha", "beta", "sigma", "z"], kind="diagnostics"
    )
    div = int(_dataset(idata.sample_stats)["diverging"].sum())
    return {
        "max_r_hat": float(summ["r_hat"].max()),
        "min_ess_bulk": float(summ["ess_bulk"].min()),
        "min_ess_tail": float(summ["ess_tail"].min()),
        "divergences": div,
        "draws_total": int(
            idata.posterior.sizes["chain"] * idata.posterior.sizes["draw"]
        ),
    }


@dataclass
class Posterior:
    """Thinned posterior draws, enough to score new rows with uncertainty."""

    bands: Bands
    alpha: np.ndarray
    beta: np.ndarray  # draws x coef
    u: np.ndarray  # draws x state
    sigma: np.ndarray
    coef_names: list[str]

    @classmethod
    def from_idata(cls, idata, bands: Bands, keep: int, seed: int) -> Posterior:
        post = _dataset(idata.posterior).stack(sample=("chain", "draw"))
        total = post.sizes["sample"]
        idx = np.random.default_rng(seed).choice(
            total, size=min(keep, total), replace=False
        )
        return cls(
            bands=bands,
            alpha=post["alpha"].values[idx],
            beta=post["beta"].values.T[idx],
            u=post["u"].values.T[idx],
            sigma=post["sigma"].values[idx],
            coef_names=list(post["beta"].coords["coef"].values),
        )

    def draws(self, df: pd.DataFrame, seed: int = 0) -> np.ndarray:
        """Probability draws, shape (draws, rows). Unseen states get u ~ N(0, sigma)."""
        banded = self.bands.transform(df)
        X, _ = self.bands.design(banded)
        s = self.bands.state_index(banded)
        eta = self.alpha[:, None] + self.beta @ X.T
        u = np.zeros_like(eta)
        seen = s >= 0
        u[:, seen] = self.u[:, s[seen]]
        if (~seen).any():
            rng = np.random.default_rng(seed)
            u[:, ~seen] = (
                rng.normal(0, 1, (len(self.sigma), int((~seen).sum())))
                * self.sigma[:, None]
            )
        return 1 / (1 + np.exp(-(eta + u)))

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Posterior mean probability (the Bayes predictive probability of default).

        Computed in row chunks: draws x rows for a whole window would not fit in memory.
        """
        chunk = 10_000
        parts = [
            self.draws(df.iloc[i : i + chunk], seed=i).mean(axis=0)
            for i in range(0, len(df), chunk)
        ]
        return np.concatenate(parts) if parts else np.array([])

    def interval(self, df: pd.DataFrame, level: float = 0.9) -> pd.DataFrame:
        d = self.draws(df)
        lo, hi = np.quantile(d, [(1 - level) / 2, (1 + level) / 2], axis=0)
        return pd.DataFrame(
            {"mean": d.mean(axis=0), "lo": lo, "hi": hi}, index=df.index
        )


def predictive_count_check(
    post: Posterior, df: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Posterior predictive check of yearly default counts.

    For each draw, simulate defaults ~ Bernoulli(p_draw) per loan and sum by year.
    Reports the 90% predictive interval of the count and whether the observed count
    falls inside it.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for fy, part in df.groupby("ApprovalFY", observed=True):
        # For each posterior draw: simulate one Bernoulli outcome per loan, then sum.
        # Done in row chunks to bound memory (draws x rows).
        sims = np.zeros(len(post.sigma), dtype=np.int64)
        for i in range(0, len(part), 10_000):
            d = post.draws(part.iloc[i : i + 10_000], seed=seed + i)
            sims += (rng.random(d.shape) < d).sum(axis=1)
        lo, hi = np.quantile(sims, [0.05, 0.95])
        obs = int(part["y"].sum())
        rows.append(
            {
                "ApprovalFY": int(fy),
                "rows": len(part),
                "observed_defaults": obs,
                "pred_mean": float(sims.mean()),
                "pred_lo90": float(lo),
                "pred_hi90": float(hi),
                "observed_inside_90": bool(lo <= obs <= hi),
            }
        )
    return pd.DataFrame(rows)


def run(
    root: Path,
    cfg_path: Path,
    *,
    draws: int = 1000,
    tune: int = 1000,
    chains: int = 4,
    keep: int = 400,
    log=print,
) -> dict[str, Any]:
    from sme_credit.dataset import (
        load_sample,
        load_spec,
        split_masks,
        windows_from_spec,
    )
    from sme_credit.modelling import artifacts, registry
    from sme_credit.modelling.calibration import out_of_fold, select_calibration
    from sme_credit.modelling.evaluation import metrics

    cfg = tomllib.loads(Path(cfg_path).read_text(encoding="utf-8"))
    exp = cfg["experiment"]
    seed = exp["seed"]
    window = cfg["training_windows"]["primary"]
    out_dir = root / exp["reports"] / "bayes"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_sample(root / exp["sample"])
    masks = split_masks(df, windows_from_spec(load_spec(root / exp["spec"])))
    fy = df["ApprovalFY"].to_numpy()
    train = df[masks["development"] & (fy >= window[0]) & (fy <= window[1])]
    val = df[masks["validation"]]

    bands = Bands.fit(train)
    cells = aggregate(bands.transform(train), train["y"].to_numpy())
    log(f"cells: {len(cells)} from {len(train)} loans")

    priors = {"default": (1.0, 0.5), "tight": (0.5, 0.25), "wide": (2.5, 1.0)}
    fits: dict[str, Any] = {}
    for name, (pb, ps) in priors.items():
        t0 = time.perf_counter()
        _, idata = fit(
            cells,
            bands,
            prior_beta=pb,
            prior_sigma=ps,
            draws=draws,
            tune=tune,
            chains=chains,
            seed=seed,
        )
        post = Posterior.from_idata(idata, bands, keep=keep, seed=seed)
        p_val = post.predict_proba(val)
        fits[name] = {
            "prior_beta_sd": pb,
            "prior_sigma_sd": ps,
            "seconds": round(time.perf_counter() - t0, 1),
            "diagnostics": diagnostics(idata),
            "sigma_mean": float(post.sigma.mean()),
            "sigma_90": [float(x) for x in np.quantile(post.sigma, [0.05, 0.95])],
            "validation_raw": metrics(val["y"].to_numpy(), p_val),
            "post": post,
            "p_val": p_val,
        }
        log(
            f"{name}: {fits[name]['diagnostics']} "
            f"val ll {fits[name]['validation_raw']['log_loss']:.5f}"
        )

    main = fits["default"]
    post = main["post"]
    groups = val["ApprovalFY"].to_numpy()
    sel = select_calibration(
        main["p_val"], val["y"].to_numpy(), groups, cfg["calibration"]["methods"]
    )
    oof = out_of_fold(main["p_val"], val["y"].to_numpy(), groups, sel["chosen"])
    windows = {"validation": metrics(val["y"].to_numpy(), oof)}
    for w in ("test", "stress"):
        part = df[masks[w]]
        windows[w] = metrics(
            part["y"].to_numpy(), sel["calibrator"].transform(post.predict_proba(part))
        )

    ppc = pd.concat(
        [
            predictive_count_check(post, df[masks[w]], seed).assign(window=w)
            for w in ("validation", "test", "stress")
        ]
    )
    ppc_train = predictive_count_check(post, train, seed).assign(window="training")
    pd.concat([ppc_train, ppc]).to_csv(
        out_dir / "posterior_predictive_counts.csv", index=False
    )

    effects = pd.DataFrame(
        {
            "coef": post.coef_names,
            "mean": post.beta.mean(0),
            "lo90": np.quantile(post.beta, 0.05, 0),
            "hi90": np.quantile(post.beta, 0.95, 0),
        }
    )
    effects.to_csv(out_dir / "coefficients.csv", index=False)
    counts = (
        train.assign(st=bands.transform(train)[GROUP])
        .groupby("st", observed=True)["y"]
        .agg(["size", "mean"])
    )
    states = pd.DataFrame(
        {
            "state": bands.states,
            "u_mean": post.u.mean(0),
            "u_lo90": np.quantile(post.u, 0.05, 0),
            "u_hi90": np.quantile(post.u, 0.95, 0),
        }
    )
    states = states.merge(
        counts.rename(columns={"size": "training_loans", "mean": "training_rate"}),
        left_on="state",
        right_index=True,
        how="left",
    )
    suppress_small_cells(states).to_csv(out_dir / "state_effects.csv", index=False)

    iv = post.interval(val.sample(n=min(20000, len(val)), random_state=seed))
    summary = {
        "training_window": window,
        "training_loans": int(len(train)),
        "cells": int(len(cells)),
        "draws": draws,
        "tune": tune,
        "chains": chains,
        "kept_draws": keep,
        "prior_sensitivity": {
            k: {kk: vv for kk, vv in v.items() if kk not in ("post", "p_val")}
            for k, v in fits.items()
        },
        "calibration": sel["chosen"],
        "calibration_oof_log_loss": sel["oof_log_loss"],
        "windows_calibrated": windows,
        "validation_interval_width_90": {
            "mean": float((iv["hi"] - iv["lo"]).mean()),
            "median": float((iv["hi"] - iv["lo"]).median()),
        },
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )

    path = root / exp["models"] / "bayes_hierarchical_primary.joblib"
    meta = artifacts.save(
        {"model": post, "calibrator": sel["calibrator"]},
        path,
        {
            "id": "bayes_hierarchical_primary",
            "training_window": window,
            "diagnostics": main["diagnostics"],
        },
    )
    registry.upsert(
        root / exp["registry"],
        {
            "id": "bayes_hierarchical_primary",
            "family": "bayesian_hierarchical_logistic",
            "status": "challenger",
            "training_window": window,
            "features": {"banded": FACTORS, "partially_pooled": GROUP},
            "params": {
                "prior_beta_sd": 1.0,
                "prior_sigma_sd": 0.5,
                "draws": draws,
                "chains": chains,
            },
            "calibration": sel["chosen"],
            "validation": windows["validation"],
            "test_exploratory": windows["test"],
            "stress": windows["stress"],
            "diagnostics": main["diagnostics"],
            "artifact": f"{exp['models']}/bayes_hierarchical_primary.joblib",
            "artifact_sha256": meta["artifact_sha256"],
            "notes": "banded inputs; state partially pooled; "
            "validation metrics out-of-fold calibrated",
        },
    )
    return summary


def main() -> int:
    root = Path(".")
    summary = run(
        root, root / "configs/experiments.toml", log=lambda m: print(m, flush=True)
    )
    print(
        json.dumps(
            {k: summary[k] for k in ("cells", "calibration", "windows_calibrated")},
            indent=2,
            default=float,
        )
    )
    return 0


if __name__ == "__main__":
    # Run via the package module so that pickled classes (Posterior, Bands) are
    # recorded as sme_credit.modelling.bayes.*, not __main__.*, and stay loadable.
    from sme_credit.modelling import bayes as _module

    raise SystemExit(_module.main())
