"""Bayesian reliability study (Phase 5): v2 of the hierarchical challenger.

    uv run --locked --extra bayes python -m sme_credit.modelling.bayes_reliability

Same model, data, bands and priors as v1 (``sme_credit.modelling.bayes``). Only
the sampling settings change (longer tuning and sampling, higher target
acceptance), so a change in diagnostics is attributable to sampling. v1 outputs
in reports/phase3/bayes/ are not touched.

Adds what v1 did not report:
- sampler-level diagnostics (energy BFMI, tree-depth saturation, step size) and
  the worst-mixing parameters;
- a prior predictive check (implied portfolio default rate under the priors);
- posterior predictive checks by approval year AND by segment;
- interval widths for seen and unseen states, and the share of validation rows
  whose processing method falls outside the training levels ("other").

The verdict is computed, not asserted: converged only if every criterion holds.
The challenger is never promoted automatically.
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.modelling.bayes import (
    FACTORS,
    GROUP,
    Bands,
    Posterior,
    _dataset,
    aggregate,
    diagnostics,
    fit,
)

MODEL_ID = "bayes_hierarchical_primary_v2"
PRIORS = {"default": (1.0, 0.5), "tight": (0.5, 0.25), "wide": (2.5, 1.0)}


def sampler_diagnostics(idata) -> dict[str, Any]:
    stats = _dataset(idata.sample_stats)
    # Energy BFMI per chain (Betancourt 2016): E[(E_t - E_{t-1})^2] / Var(E).
    energy = np.asarray(stats["energy"].values, dtype=float)  # chain x draw
    bfmi = np.square(np.diff(energy, axis=1)).mean(axis=1) / energy.var(axis=1)
    out: dict[str, Any] = {
        "bfmi_min": float(np.min(bfmi)),
        "divergences": int(stats["diverging"].sum()),
        "step_size_mean": float(stats["step_size"].mean()),
    }
    if "reached_max_treedepth" in stats:
        out["max_treedepth_hits"] = int(stats["reached_max_treedepth"].sum())
    if "tree_depth" in stats:
        out["tree_depth_max"] = int(stats["tree_depth"].max())
    return out


def worst_parameters(idata, k: int = 10) -> pd.DataFrame:
    import arviz as az

    summ = az.summary(
        idata, var_names=["alpha", "beta", "sigma", "z"], kind="diagnostics"
    )
    return (
        summ.sort_values("r_hat", ascending=False)
        .head(k)
        .reset_index(names="parameter")[["parameter", "r_hat", "ess_bulk", "ess_tail"]]
    )


def convergence_verdict(diag: dict, sampler: dict, cfg: dict) -> dict[str, Any]:
    checks = {
        f"max R-hat < {cfg['rhat_limit']}": diag["max_r_hat"] < cfg["rhat_limit"],
        f"min bulk ESS >= {cfg['ess_bulk_min']}": diag["min_ess_bulk"]
        >= cfg["ess_bulk_min"],
        f"min tail ESS >= {cfg['ess_bulk_min']}": diag["min_ess_tail"]
        >= cfg["ess_bulk_min"],
        "no divergences": diag["divergences"] == 0,
        "energy BFMI >= 0.3": sampler["bfmi_min"] >= 0.3,
    }
    return {"checks": checks, "converged": bool(all(checks.values()))}


def prior_predictive(model, cells: pd.DataFrame, draws: int, seed: int) -> dict:
    """Implied portfolio default rate (training cells) under the priors alone."""
    import pymc as pm

    with model:
        prior = pm.sample_prior_predictive(draws=draws, random_seed=seed)
    k = _dataset(prior.prior_predictive)["k"].values.reshape(draws, -1)
    n = cells["n"].to_numpy()
    rate = k.sum(axis=1) / n.sum()
    cell_rate = k / n
    q = np.quantile(rate, [0.05, 0.5, 0.95])
    return {
        "draws": draws,
        "portfolio_default_rate_q05_q50_q95": [float(x) for x in q],
        "share_of_cells_with_rate_above_50pct_mean": float((cell_rate > 0.5).mean()),
        "observed_training_rate": float(cells["k"].sum() / n.sum()),
        "reading": "The priors should allow, but not force, the observed rate.",
    }


def predictive_group_check(
    post: Posterior, df: pd.DataFrame, by: str, seed: int, min_rows: int = 500
) -> pd.DataFrame:
    """Posterior predictive check of default counts per level of ``by``.

    For each kept draw, one Bernoulli outcome per loan is simulated and summed.
    Levels with fewer than ``min_rows`` loans are suppressed.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for level, part in df.groupby(by, observed=True):
        if len(part) < min_rows:
            continue
        sims = np.zeros(len(post.sigma), dtype=np.int64)
        for i in range(0, len(part), 10_000):
            d = post.draws(part.iloc[i : i + 10_000], seed=seed + i)
            sims += (rng.random(d.shape) < d).sum(axis=1)
        lo, hi = np.quantile(sims, [0.05, 0.95])
        obs = int(part["y"].sum())
        rows.append(
            {
                "group": by,
                "level": str(level),
                "rows": len(part),
                "observed_defaults": obs,
                "pred_mean": float(sims.mean()),
                "pred_lo90": float(lo),
                "pred_hi90": float(hi),
                "observed_inside_90": bool(lo <= obs <= hi),
            }
        )
    return pd.DataFrame(rows)


def interval_widths(post: Posterior, df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """90% credible-interval width of PD by seen/unseen state and size band."""
    sample = df.sample(n=min(20_000, len(df)), random_state=seed)
    iv = post.interval(sample)
    banded = post.bands.transform(sample)
    seen = post.bands.state_index(banded) >= 0
    width = (iv["hi"] - iv["lo"]).to_numpy()
    out = pd.DataFrame(
        {
            "state_seen_in_training": np.where(seen, "seen", "unseen"),
            "size_band": banded["size_band"].to_numpy(),
            "width": width,
            "mean_pd": iv["mean"].to_numpy(),
        }
    )
    return (
        out.groupby(["state_seen_in_training", "size_band"], observed=True)
        .agg(
            loans=("width", "size"),
            width_median=("width", "median"),
            width_p90=("width", lambda s: float(np.quantile(s, 0.9))),
            mean_pd=("mean_pd", "mean"),
        )
        .reset_index()
    )


def run(root: Path, log=print) -> dict[str, Any]:
    from sme_credit.dataset import (
        load_sample,
        load_spec,
        split_masks,
        windows_from_spec,
    )
    from sme_credit.modelling import artifacts, registry
    from sme_credit.modelling.calibration import out_of_fold, select_calibration
    from sme_credit.modelling.evaluation import metrics

    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    bcfg = hcfg["bayes_v2"]
    exp = cfg["experiment"]
    seed = exp["seed"]
    window = cfg["training_windows"]["primary"]
    out_dir = root / hcfg["paths"]["reports"] / "bayes_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = load_sample(root / exp["sample"])
    masks = split_masks(df, windows_from_spec(load_spec(root / exp["spec"])))
    fy = df["ApprovalFY"].to_numpy()
    train = df[masks["development"] & (fy >= window[0]) & (fy <= window[1])]
    val = df[masks["validation"]]
    bands = Bands.fit(train)
    cells = aggregate(bands.transform(train), train["y"].to_numpy())
    log(f"v2: {len(cells)} cells from {len(train)} loans")

    fits: dict[str, Any] = {}
    for name, (pb, ps) in PRIORS.items():
        t0 = time.perf_counter()
        model, idata = fit(
            cells,
            bands,
            prior_beta=pb,
            prior_sigma=ps,
            draws=bcfg["draws"],
            tune=bcfg["tune"],
            chains=bcfg["chains"],
            seed=seed,
            target_accept=bcfg["target_accept"],
        )
        diag = diagnostics(idata)
        samp = sampler_diagnostics(idata)
        post = Posterior.from_idata(idata, bands, keep=bcfg["keep"], seed=seed)
        p_val = post.predict_proba(val)
        fits[name] = {
            "prior_beta_sd": pb,
            "prior_sigma_sd": ps,
            "seconds": round(time.perf_counter() - t0, 1),
            "diagnostics": diag,
            "sampler": samp,
            "verdict": convergence_verdict(diag, samp, bcfg),
            "sigma_mean": float(post.sigma.mean()),
            "sigma_90": [float(x) for x in np.quantile(post.sigma, [0.05, 0.95])],
            "validation_raw": metrics(val["y"].to_numpy(), p_val),
            "_post": post,
            "_p_val": p_val,
        }
        if name == "default":
            worst_parameters(idata).to_csv(
                out_dir / "worst_parameters.csv", index=False
            )
            fits[name]["prior_predictive"] = prior_predictive(
                model, cells, bcfg["prior_predictive_draws"], seed
            )
        log(f"{name}: {diag} {samp} converged={fits[name]['verdict']['converged']}")

    main = fits["default"]
    post = main["_post"]
    groups = val["ApprovalFY"].to_numpy()
    sel = select_calibration(
        main["_p_val"], val["y"].to_numpy(), groups, cfg["calibration"]["methods"]
    )
    oof = out_of_fold(main["_p_val"], val["y"].to_numpy(), groups, sel["chosen"])
    windows = {"validation": metrics(val["y"].to_numpy(), oof)}
    for w in ("test", "stress"):
        part = df[masks[w]]
        windows[w] = metrics(
            part["y"].to_numpy(), sel["calibrator"].transform(post.predict_proba(part))
        )

    checks = []
    for w in ("development", "validation", "test", "stress"):
        part = train if w == "development" else df[masks[w]]
        banded = bands.transform(part)
        enriched = part.assign(
            size_band=banded["size_band"].to_numpy(),
            ProcessingMethod_band=banded["ProcessingMethod"].to_numpy(),
        )
        for by in ("ApprovalFY", "BusinessType", "size_band", "ProcessingMethod_band"):
            checks.append(
                predictive_group_check(post, enriched, by, seed).assign(window=w)
            )
    ppc = pd.concat(checks, ignore_index=True)
    ppc.to_csv(out_dir / "posterior_predictive_by_group.csv", index=False)

    widths = pd.concat(
        [
            interval_widths(post, df[masks[w]], seed).assign(window=w)
            for w in ("validation", "test")
        ]
    )
    widths.to_csv(out_dir / "interval_widths.csv", index=False)

    coverage = {}
    for w in ("validation", "test", "stress"):
        b = bands.transform(df[masks[w]])
        coverage[w] = {
            "rows": int(len(b)),
            "unseen_state_share": float((bands.state_index(b) < 0).mean()),
            "processing_other_share": float((b["ProcessingMethod"] == "other").mean()),
        }

    summary = {
        "model_id": MODEL_ID,
        "model": "same as bayes_hierarchical_primary (v1); sampling settings changed",
        "sampling": {k: bcfg[k] for k in ("tune", "draws", "chains", "target_accept")},
        "training_window": window,
        "training_loans": int(len(train)),
        "cells": int(len(cells)),
        "factors": FACTORS,
        "partially_pooled": GROUP,
        "prior_sensitivity": {
            k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
            for k, v in fits.items()
        },
        "calibration": sel["chosen"],
        "calibration_oof_log_loss": sel["oof_log_loss"],
        "windows_calibrated": windows,
        "category_coverage": coverage,
        "ppc_inside_90_share": {
            g: float(part["observed_inside_90"].mean())
            for g, part in ppc.groupby("group")
        },
        "promotion": "not promoted: challenger only; selection rule unchanged",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )

    path = root / hcfg["paths"]["models"] / f"{MODEL_ID}.joblib"
    meta = artifacts.save(
        {"model": post, "calibrator": sel["calibrator"]},
        path,
        {
            "id": MODEL_ID,
            "training_window": window,
            "diagnostics": main["diagnostics"],
            "sampler": main["sampler"],
        },
    )
    registry.upsert(
        root / exp["registry"],
        {
            "id": MODEL_ID,
            "family": "bayesian_hierarchical_logistic",
            "status": "challenger",
            "training_window": window,
            "features": {"banded": FACTORS, "partially_pooled": GROUP},
            "params": {
                "prior_beta_sd": 1.0,
                "prior_sigma_sd": 0.5,
                **summary["sampling"],
            },
            "calibration": sel["chosen"],
            "validation": windows["validation"],
            "test_exploratory": windows["test"],
            "stress": windows["stress"],
            "diagnostics": main["diagnostics"],
            "artifact": str(path.relative_to(root)),
            "artifact_sha256": meta["artifact_sha256"],
            "notes": "Phase 5 reliability re-run of v1 with longer sampling; "
            f"converged={main['verdict']['converged']}; not promoted",
        },
    )
    return summary


def main() -> int:
    s = run(Path("."), log=lambda m: print(m, flush=True))
    print(
        json.dumps(
            {k: s[k] for k in ("calibration", "windows_calibrated")}, default=float
        )
    )
    print("converged:", s["prior_sensitivity"]["default"]["verdict"]["converged"])
    return 0


if __name__ == "__main__":
    from sme_credit.modelling import bayes_reliability as _module

    raise SystemExit(_module.main())
