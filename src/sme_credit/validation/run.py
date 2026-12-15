"""Internal validation run (Phase 5). Not external validation.

    uv run --locked python -m sme_credit.validation.run

Rescores the stored models (no refitting), checks that the stored Stage 3 metrics
are reproduced exactly, then writes aggregate validation tables to
reports/phase5/validation/ and the generated report docs/validation_report.md.
Loan-level scores stay in data/processed/phase5/ (gitignored).

Protocol labels (attached to every table):
- validation FY2009-11: selection window; calibrated values are out-of-fold by year;
- test FY2012-14: exploratory, outcomes previously inspected, never used for choices;
- stress FY2015-16: informational, withheld-outcome share above the maturity limit.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.metrics import brier, logloss, roc_auc
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts
from sme_credit.validation import loan_dates, scoring
from sme_credit.validation import stats as vs

PROTOCOL = {
    "validation": "selection window; out-of-fold calibrated by approval year",
    "test": "exploratory; outcomes previously inspected; never used for choices",
    "stress": "informational; withheld-outcome share above the maturity limit",
}
SIZE_EDGES = [0, 50_000, 150_000, 350_000, 1_000_000, np.inf]
SIZE_LABELS = ["<50k", "50k-150k", "150k-350k", "350k-1m", ">=1m"]
SEGMENTS = [
    "BusinessType",
    "ProcessingMethod",
    "FranchiseStatus",
    "RevolverStatus",
    "size_band",
    "BorrState",
]
BOOT_METRICS = [
    "roc_auc",
    "pr_auc",
    "brier",
    "log_loss",
    "citl",
    "calibration_slope",
    "oe_ratio",
]


def phase5_models(root: Path, hcfg: dict) -> dict[str, dict]:
    """Phase 5 challengers, included when their artifacts exist."""
    out = {}
    v2 = root / hcfg["paths"]["reports"] / "bayes_v2" / "summary.json"
    art = root / hcfg["paths"]["models"] / "bayes_hierarchical_primary_v2.joblib"
    if v2.exists() and art.exists():
        s = json.loads(v2.read_text("utf-8"))
        out["bayes_hierarchical_primary_v2"] = {
            "artifact": art,
            "calibration": s["calibration"],
            "stored": s["windows_calibrated"],
            "champion": False,
        }
    return out


def hazard_scores(root: Path, hcfg: dict) -> pd.DataFrame | None:
    """Five-year cumulative-incidence PD from the survival module, if it has run."""
    path = root / hcfg["paths"]["predictions"] / "hazard_scores.pkl"
    return pd.read_pickle(path) if path.exists() else None


def _stat(y, p):
    m = vs.full_metrics(y, p)
    return {k: m[k] for k in BOOT_METRICS}


PAIRED_METRICS = {"log_loss": logloss, "brier": brier, "roc_auc": roc_auc}


def paired_difference(y, p_model, p_champion, blocks, strata, replicates, seed):
    """Block-bootstrap interval for (model - champion), resampling the same loans.

    Both models are scored on every replicate's identical loans, so the interval
    reflects the uncertainty of the difference, not of each metric separately.
    Lower log loss and Brier are better; higher ROC-AUC is better.
    """
    pair = np.column_stack([p_model, p_champion])

    def stat(yy, idx):
        return {
            k: f(yy, pair[idx, 0]) - f(yy, pair[idx, 1])
            for k, f in PAIRED_METRICS.items()
        }

    idx = np.arange(len(y))
    point = stat(y, idx)
    b = vs.block_bootstrap(
        y, idx, blocks, stat, strata=strata, replicates=replicates, seed=seed
    )
    return [
        {"metric": k, "difference": point[k], **b.loc[k].to_dict()}
        for k in PAIRED_METRICS
    ]


def benchmarks(df: pd.DataFrame, masks: dict, champion_training_rate: float) -> dict:
    """Reference forecasts for the Brier skill score (constant per loan).

    - training_prior: the champion's training default rate (what a model with no
      inputs, trained on the same data, would predict) - a feasible forecast;
    - last_matured_cohort: for approval year t, the observed rate of cohort t-6,
      the most recent cohort whose five-year outcome was known at approval - a
      feasible forecast;
    - window_oracle: the window's own observed rate - NOT feasible (uses the
      outcomes); it isolates skill beyond a perfectly known average level.
    """
    yearly = df.groupby("ApprovalFY", observed=True)["y"].mean()
    out = {}
    for w in scoring.WINDOWS:
        sub = df[masks[w]]
        fy = sub["ApprovalFY"].astype(int).to_numpy()
        out[w] = {
            "training_prior": np.full(len(sub), champion_training_rate),
            "last_matured_cohort": yearly.reindex(fy - 6).to_numpy(),
            "window_oracle": np.full(len(sub), sub["y"].mean()),
        }
    return out


REFIT_SCHEME = "approval_month_blocks_refit_calibrator"
REFIT_METRICS = [
    "citl",
    "calibration_slope",
    "oe_ratio",
    "roc_auc",
    "brier",
    "log_loss",
]


def _refit_bootstrap(
    scores,
    mid,
    method,
    w,
    idx,
    val_idx,
    val_y,
    val_months,
    val_years,
    y,
    months,
    years,
    replicates,
    seed,
) -> pd.DataFrame:
    """Calibrator-refit block bootstrap for one model and window (see stats)."""
    raw_val = scores.loc[val_idx, f"raw_{mid}"].to_numpy()
    raw_w = scores.loc[idx, f"raw_{mid}"].to_numpy()

    def metric(yy, pp):
        m = vs.full_metrics(yy, pp)
        return {k: m[k] for k in REFIT_METRICS}

    return vs.refit_calibration_bootstrap(
        raw_val,
        val_y,
        val_months,
        val_years,
        raw_w,
        y,
        months,
        years,
        method=method,
        metric=metric,
        replicates=replicates,
        seed=seed,
        same_sample=(w == "validation"),
    )


def run(root: Path, log=print) -> dict[str, Any]:
    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    vcfg = hcfg["validation"]
    seed = cfg["experiment"]["seed"]
    out_dir = root / hcfg["paths"]["reports"] / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = root / hcfg["paths"]["predictions"]

    sample = load_sample(root / cfg["experiment"]["sample"])
    masks = split_masks(
        sample, windows_from_spec(load_spec(root / cfg["experiment"]["spec"]))
    )
    df = loan_dates.load(root, sample, cache=pred_dir / "loan_dates.pkl")
    df["size_band"] = pd.cut(
        df["GrossApproval"], SIZE_EDGES, labels=SIZE_LABELS, right=False
    )
    df["approval_month"] = df["ApprovalDate"].dt.to_period("M").astype(str)

    stage3 = scoring.stage3_models(root)
    models = {**stage3, **phase5_models(root, hcfg)}
    scores = scoring.score_all(root, df, masks, models)
    check = scoring.reproduction_check(df, masks, scores, models)
    check.to_csv(out_dir / "reproduction_check.csv", index=False)
    if not check["match"].all():
        bad = check[~check["match"]]
        raise RuntimeError(f"stored metrics not reproduced:\n{bad}")
    log(f"reproduction: {len(check)} stored metrics matched exactly")

    hz = hazard_scores(root, hcfg)
    if hz is not None:
        scores = scores.join(hz, how="left")
        models["hazard_competing_risks"] = {"champion": False}
    scores.to_pickle(pred_dir / "validation_scores.pkl")

    res = json.loads((root / "reports/phase3/results.json").read_text("utf-8"))
    champ = res["champion"]
    train_rate = res["models"][champ]["training_rate"]
    bench = benchmarks(df, masks, train_rate)
    focus = [champ, "logistic_primary", "bayes_hierarchical_primary"] + [
        m for m in models if m not in stage3
    ]

    metric_rows, boot_rows, skill_rows, year_rows, seg_rows, rel_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    paired_rows: list[dict] = []
    val_idx = np.flatnonzero(masks["validation"])
    val_sub = df.iloc[val_idx]
    val_y = val_sub["y"].to_numpy().astype(float)
    val_months = val_sub["approval_month"].to_numpy()
    val_years = val_sub["ApprovalFY"].astype(int).to_numpy()
    for w in scoring.WINDOWS:
        idx = np.flatnonzero(masks[w])
        sub = df.iloc[idx]
        y = sub["y"].to_numpy().astype(float)
        months = sub["approval_month"].to_numpy()
        years = sub["ApprovalFY"].astype(int).to_numpy()
        year_ci = vs.grouped_rate_interval(
            y,
            months,
            years,
            years,
            replicates=vcfg["replicates"],
            seed=seed,
        )
        for mid in models:
            for kind in ("raw", "cal"):
                p = scores.loc[idx, f"{kind}_{mid}"].to_numpy()
                if np.isnan(p).any():
                    continue
                m = vs.full_metrics(y, p)
                metric_rows.append({"model": mid, "window": w, "score": kind, **m})
            p = scores.loc[idx, f"cal_{mid}"].to_numpy()
            if np.isnan(p).any():
                continue
            for name, ref in bench[w].items():
                ok = ~np.isnan(ref)
                skill_rows.append(
                    {
                        "model": mid,
                        "window": w,
                        "benchmark": name,
                        "feasible_forecast": name != "window_oracle",
                        "brier_model": float(np.mean((y[ok] - p[ok]) ** 2)),
                        "brier_benchmark": float(np.mean((y[ok] - ref[ok]) ** 2)),
                        "brier_skill_score": vs.brier_skill(y[ok], p[ok], ref[ok]),
                    }
                )
            for fy in np.unique(years):
                sel = years == fy
                mm = vs.full_metrics(y[sel], p[sel])
                lo, hi = vs.wilson(np.array([mm["defaults"]]), np.array([mm["n"]]))
                year_rows.append(
                    {
                        "model": mid,
                        "window": w,
                        "ApprovalFY": int(fy),
                        **mm,
                        "observed_lo": float(year_ci.at[fy, "block_lo"]),
                        "observed_hi": float(year_ci.at[fy, "block_hi"]),
                        "naive_lo": float(lo[0]),
                        "naive_hi": float(hi[0]),
                    }
                )
            if mid in focus:
                for scheme, blocks, strata in (
                    ("approval_month_blocks_by_year", months, years),
                    ("approval_year_blocks", years, None),
                ):
                    b = vs.block_bootstrap(
                        y,
                        p,
                        blocks,
                        _stat,
                        strata=strata,
                        replicates=vcfg["replicates"],
                        seed=seed,
                    )
                    for metric, r in b.iterrows():
                        boot_rows.append(
                            {
                                "model": mid,
                                "window": w,
                                "scheme": scheme,
                                "metric": metric,
                                **r.to_dict(),
                            }
                        )
                method = models[mid].get("calibration")
                if method and f"raw_{mid}" in scores.columns:
                    for metric, r in _refit_bootstrap(
                        scores,
                        mid,
                        method,
                        w,
                        idx,
                        val_idx,
                        val_y,
                        val_months,
                        val_years,
                        y,
                        months,
                        years,
                        vcfg["replicates"],
                        seed,
                    ).iterrows():
                        boot_rows.append(
                            {
                                "model": mid,
                                "window": w,
                                "scheme": REFIT_SCHEME,
                                "metric": metric,
                                **r.to_dict(),
                            }
                        )
                if mid != champ:
                    for r in paired_difference(
                        y,
                        p,
                        scores.loc[idx, f"cal_{champ}"].to_numpy(),
                        months,
                        years,
                        vcfg["replicates"],
                        seed,
                    ):
                        paired_rows.append(
                            {
                                "model": mid,
                                "champion": champ,
                                "window": w,
                                "scheme": "approval_month_blocks_by_year",
                                **r,
                            }
                        )
                log(f"bootstrap done: {mid} {w}")
            if mid == champ or mid == "hazard_competing_risks":
                rel = vs.reliability(
                    y,
                    p,
                    vcfg["reliability_bins"],
                    blocks=months,
                    strata=years,
                    replicates=vcfg["replicates"],
                    seed=seed,
                )
                rel_rows.append(rel.assign(model=mid, window=w))
                for seg in SEGMENTS:
                    seg_rows.append(
                        vs.segment_calibration(
                            sub,
                            y,
                            p,
                            seg,
                            min_loans=vcfg["min_segment_loans"],
                            min_defaults=vcfg["min_segment_defaults"],
                            blocks=months,
                            strata=years,
                            replicates=vcfg["replicates"],
                            seed=seed,
                        ).assign(model=mid, window=w)
                    )

    cut = vs.cutoffs_from_validation(
        scores.loc[val_idx, f"cal_{champ}"].to_numpy(), vcfg["reject_shares"]
    )
    thr = pd.concat(
        [
            vs.threshold_table(
                df["y"].to_numpy()[np.flatnonzero(masks[w])].astype(float),
                scores.loc[np.flatnonzero(masks[w]), f"cal_{champ}"].to_numpy(),
                cut,
            ).assign(model=champ, window=w)
            for w in scoring.WINDOWS
        ]
    )

    dist_rows = []
    for w in scoring.WINDOWS:
        idx = np.flatnonzero(masks[w])
        for kind in ("raw", "cal"):
            q = np.quantile(
                scores.loc[idx, f"{kind}_{champ}"], [0.05, 0.25, 0.5, 0.75, 0.95]
            )
            dist_rows.append(
                {
                    "model": champ,
                    "window": w,
                    "score": kind,
                    **{
                        f"q{int(k * 100):02d}": v
                        for k, v in zip([0.05, 0.25, 0.5, 0.75, 0.95], q, strict=True)
                    },
                }
            )

    window_rows = []
    for mid, m in res["models"].items():
        for w in scoring.WINDOWS:
            c = m["windows"][w]["calibrated"]
            window_rows.append(
                {
                    "model": mid,
                    "family": m["family"],
                    "training_window": "FY{}-{}".format(*m["training_window"]),
                    "window": w,
                    "training_rows": m["training_rows"],
                    "training_rate": m["training_rate"],
                    "calibration": m["calibration"],
                    "log_loss": c["log_loss"],
                    "roc_auc": c["roc_auc"],
                    "mean_pd": c["mean_predicted"],
                    "observed_rate": c["default_rate"],
                }
            )

    def save(frame: pd.DataFrame, name: str) -> None:
        if "window" in frame.columns:
            frame = frame.assign(protocol=frame["window"].map(PROTOCOL))
        frame.assign(evidence="Measured").to_csv(out_dir / name, index=False)

    save(pd.DataFrame(metric_rows), "metrics.csv")
    save(pd.DataFrame(boot_rows), "bootstrap_intervals.csv")
    save(pd.DataFrame(skill_rows), "brier_skill.csv")
    save(pd.DataFrame(paired_rows), "paired_differences.csv")
    save(pd.DataFrame(year_rows), "yearly.csv")
    save(pd.concat(seg_rows, ignore_index=True), "segment_calibration.csv")
    save(pd.concat(rel_rows, ignore_index=True), "reliability.csv")
    save(thr, "thresholds.csv")
    save(pd.DataFrame(dist_rows), "score_distribution.csv")
    save(pd.DataFrame(window_rows), "training_window_sensitivity.csv")

    summary = {
        "champion": champ,
        "models": list(models),
        "bootstrapped_models": focus,
        "replicates": vcfg["replicates"],
        "protocol": PROTOCOL,
        "cutoffs_from_validation": {str(k): v for k, v in cut.items()},
        "reproduction_all_match": bool(check["match"].all()),
        "sample_sha256": artifacts.sha256_file(root / cfg["experiment"]["sample"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", "utf-8")
    return summary


def main() -> int:
    from sme_credit.validation import report

    s = run(Path("."), log=lambda m: print(m, flush=True))
    report.write(Path("."))
    print(
        json.dumps({k: s[k] for k in ("champion", "models", "reproduction_all_match")})
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
