"""Survival and competing-risks study (Phase 5, workstream C).

Run:  uv run --locked python -m sme_credit.survival.run

Populations
- primary: the Stage 3 modelling sample (resolved loans, PIF or CHGOFF, horizon
  complete). Every loan has an observed exit, so there is no censoring before the
  10-year administrative limit. It is the population of the five-year label.
- sensitivity: primary plus EXEMPT loans (outcome withheld; per the SBA dictionary
  "disbursed but not cancelled, paid in full or charged off") from the same approval
  years, right-censored at the data date. Treating EXEMPT as event-free until the
  data date is an Assumption.

Outputs (aggregates only, every table with an ``evidence`` column):
reports/phase5/survival/*.csv and summary.json. Loan-level hazard scores go to
data/processed/phase5/hazard_scores.pkl (gitignored); the fitted model to
models/phase5/ (gitignored).
"""

from __future__ import annotations

import json
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import roc_auc
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.labels import PIF_BATCH_DATES
from sme_credit.modelling import artifacts, registry
from sme_credit.modelling.calibration import out_of_fold, select_calibration
from sme_credit.modelling.evaluation import metrics
from sme_credit.survival.events import (
    DEFAULT,
    REPAY,
    event_history,
    observed_intervals,
    person_period,
)
from sme_credit.survival.lifetable import life_table
from sme_credit.survival.model import HazardModel
from sme_credit.validation import loan_dates
from sme_credit.validation.stats import block_bootstrap

MODEL_ID = "hazard_competing_risks"
WINDOWS = ("development", "validation", "test", "stress")
PROTOCOL = {
    "development": "in-sample (training window)",
    "validation": "out-of-time; calibration fitted here (leave-one-year-out)",
    "test": "out-of-time; EXPLORATORY (inspected in Phase 2)",
    "stress": "out-of-time; descriptive (fails withheld-share maturity limit)",
}


def _safe_auc(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    """ROC-AUC for a bootstrap replicate; NaN when the replicate has one class."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return {"roc_auc": float("nan")}
    return {"roc_auc": roc_auc(y, np.asarray(p))}


def _cif_bootstrap(
    hist: pd.DataFrame,
    blocks: np.ndarray,
    strata: np.ndarray,
    horizons: list[int],
    max_years: int,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    """Block-bootstrap percentile intervals for the default and repayment CIFs."""

    def stat(idx, _):
        lt = life_table(hist.iloc[idx], max_years).set_index("k")
        out = {}
        for h in horizons:
            out[f"cif_default_{h}"] = lt.at[h, "cif_default"]
            out[f"cif_repay_{h}"] = lt.at[h, "cif_repay"]
        return out

    idx = np.arange(len(hist))
    return block_bootstrap(
        idx, idx, blocks, stat, strata=strata, replicates=replicates, seed=seed
    )


def _horizon_rows(
    lt: pd.DataFrame, boot: pd.DataFrame | None, horizons: list[int], extra: dict
) -> list[dict]:
    rows = []
    t = lt.set_index("k")
    for h in horizons:
        row = {
            **extra,
            "horizon_years": h,
            "at_risk_start_of_year": int(t.at[h, "at_risk"]),
            "cif_default": t.at[h, "cif_default"],
            "cif_repay": t.at[h, "cif_repay"],
            "event_free": t.at[h, "event_free"],
        }
        if boot is not None:
            for kind in ("default", "repay"):
                key = f"cif_{kind}_{h}"
                row[f"cif_{kind}_lo"] = boot.at[key, "lo"]
                row[f"cif_{kind}_hi"] = boot.at[key, "hi"]
            row["bootstrap_blocks"] = int(boot["blocks"].iloc[0])
        rows.append(row)
    return rows


def pif_timing_quality(df: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """How much of the repayment timing is usable, by window."""
    batch = pd.to_datetime(list(PIF_BATCH_DATES))
    rows = []
    for w, sub in df.groupby("window", sort=False):
        h = hist.loc[sub.index]
        pif = sub["LoanStatus"].eq("PIF")
        d = sub.loc[pif, "PaidInFullDate"]
        rows.append(
            {
                "window": w,
                "pif_loans": int(pif.sum()),
                "pif_on_2005_batch_dates": int(d.isin(batch).sum()),
                "pif_batch_share": float(d.isin(batch).mean()) if pif.any() else np.nan,
                "pif_month_end_share": float(d.dt.is_month_end.mean())
                if pif.any()
                else np.nan,
                "pif_timing_invalid": int((pif & ~h["valid"]).sum()),
                "chgoff_timing_invalid": int(
                    (sub["LoanStatus"].eq("CHGOFF") & ~h["valid"]).sum()
                ),
            }
        )
    out = pd.DataFrame(rows)
    out["evidence"] = "Measured"
    return out


def _calibrate(
    raw: dict[str, np.ndarray], df: pd.DataFrame, masks: dict, methods: list[str]
):
    val = np.asarray(masks["validation"])
    y_val = df["y"].to_numpy()[val]
    groups = df["ApprovalFY"].to_numpy()[val]
    sel = select_calibration(raw["validation"], y_val, groups, methods)
    cal = {"validation": out_of_fold(raw["validation"], y_val, groups, sel["chosen"])}
    for w in ("test", "stress"):
        cal[w] = sel["calibrator"].transform(raw[w])
    return sel, cal


def run(root: Path, log=print) -> dict[str, Any]:
    t0 = time.time()
    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    scfg, vcfg = hcfg["survival"], hcfg["validation"]
    seed = cfg["experiment"]["seed"]
    max_years, horizons = scfg["max_years"], list(scfg["horizons"])
    out_dir = root / hcfg["paths"]["reports"] / "survival"
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_dir = root / hcfg["paths"]["predictions"]
    pred_dir.mkdir(parents=True, exist_ok=True)

    spec_windows = windows_from_spec(load_spec(root / cfg["experiment"]["spec"]))
    sample = load_sample(root / cfg["experiment"]["sample"])
    masks = {k: np.asarray(v) for k, v in split_masks(sample, spec_windows).items()}
    df = loan_dates.load(root, sample, cache=pred_dir / "loan_dates.pkl")
    df["approval_month"] = df["ApprovalDate"].dt.to_period("M").astype(str)
    hist = event_history(df, max_years)
    asof = df["AsOfDate"].max()
    log(
        f"histories: {len(hist)} loans, "
        f"{int((~hist['valid']).sum())} with invalid timing"
    )

    # ---- 1. Data quality of event timing -------------------------------------
    quality = pif_timing_quality(df, hist)
    quality.to_csv(out_dir / "pif_timing_quality.csv", index=False)

    # ---- 2. Nonparametric CIF by window, with block-bootstrap intervals --------
    obs_k = observed_intervals(df["FirstDisbursementDate"], df["AsOfDate"], max_years)
    np_rows, check_rows = [], []
    for i, w in enumerate(WINDOWS):
        m = masks[w]
        h = hist[m]
        lt = life_table(h, max_years)
        boot = _cif_bootstrap(
            h,
            df.loc[m, "approval_month"].to_numpy(),
            df.loc[m, "ApprovalFY"].to_numpy(),
            horizons,
            max_years,
            vcfg["replicates"],
            seed + i,
        )
        rows = _horizon_rows(lt, boot, horizons, {"window": w, "protocol": PROTOCOL[w]})
        valid = h["valid"].to_numpy()
        for r in rows:
            # Share of loans whose calendar follow-up reaches the horizon. Below 1,
            # the resolved-only primary population is selected at that horizon.
            r["follow_up_complete_share"] = float(
                (obs_k[m][valid] >= r["horizon_years"]).mean()
            )
        np_rows += rows
        five = lt.set_index("k").at[5, "cif_default"]
        check_rows.append(
            {
                "window": w,
                "loans": int(m.sum()),
                "timing_valid_loans": int(valid.sum()),
                "label_default_rate": float(df.loc[m, "y"].mean()),
                "label_rate_timing_valid": float(
                    df.loc[m, "y"].to_numpy()[valid].mean()
                ),
                "cif_default_5y": float(five),
                "abs_diff_timing_valid": abs(
                    float(five) - float(df.loc[m, "y"].to_numpy()[valid].mean())
                ),
            }
        )
        log(f"nonparametric CIF: {w}")
    nonpar = pd.DataFrame(np_rows)
    nonpar["population"] = "primary (resolved loans)"
    nonpar["interpretable"] = nonpar["follow_up_complete_share"] >= 0.999
    nonpar["evidence"] = "Measured"
    nonpar.to_csv(out_dir / "nonparametric_cif.csv", index=False)
    identity = pd.DataFrame(check_rows)
    identity["evidence"] = "Measured"
    identity.to_csv(out_dir / "label_identity_check.csv", index=False)

    # ---- 3. CIF by approval cohort (no intervals; descriptive) ----------------
    cohort_rows = []
    for fy, idx in df.groupby("ApprovalFY").indices.items():
        lt = life_table(hist.iloc[idx], max_years)
        rows = _horizon_rows(
            lt, None, horizons, {"approval_fy": int(fy), "loans": len(idx)}
        )
        for r in rows:
            r["follow_up_complete_share"] = float(
                (obs_k[idx][hist["valid"].to_numpy()[idx]] >= r["horizon_years"]).mean()
            )
        cohort_rows += rows
    cohort = pd.DataFrame(cohort_rows)
    cohort["interpretable"] = cohort["follow_up_complete_share"] >= 0.999
    cohort["evidence"] = "Measured"
    cohort.to_csv(out_dir / "cif_by_cohort.csv", index=False)

    # ---- 4. EXEMPT sensitivity (withheld outcomes censored at the data date) --
    all_dates = pd.read_pickle(pred_dir / "loan_dates.pkl")
    sens_rows = []
    for w in WINDOWS:
        lo, hi = spec_windows[w]
        ex = all_dates[
            all_dates["LoanStatus"].eq("EXEMPT")
            & all_dates["ApprovalFY"].between(lo, hi)
            & all_dates["FirstDisbursementDate"].notna()
        ]
        h_ex = event_history(ex, max_years)
        pop = pd.concat([hist[masks[w]], h_ex], ignore_index=True)
        lt_p = life_table(hist[masks[w]], max_years).set_index("k")
        lt_s = life_table(pop, max_years).set_index("k")
        for h in horizons:
            sens_rows.append(
                {
                    "window": w,
                    "horizon_years": h,
                    "primary_loans": int(masks[w].sum()),
                    "exempt_loans_added": len(ex),
                    "exempt_share": len(ex) / (len(ex) + int(masks[w].sum())),
                    "cif_default_primary": lt_p.at[h, "cif_default"],
                    "cif_default_with_exempt_censored": lt_s.at[h, "cif_default"],
                    "evidence": "Measured (EXEMPT treated as event-free to the data "
                    "date: Assumption)",
                }
            )
    sens = pd.DataFrame(sens_rows)
    sens.to_csv(out_dir / "exempt_sensitivity.csv", index=False)
    log("EXEMPT sensitivity done")

    # ---- 5. Competing-risks regression -----------------------------------------
    schema = schema_from_config(cfg["features"])
    lo, hi = cfg["training_windows"][scfg["training_window"]]
    train = masks["development"] & df["ApprovalFY"].between(lo, hi).to_numpy()
    train_df = df[train].reset_index(drop=True)
    pp = person_period(hist[train].reset_index(drop=True))
    log(f"person-period rows: {len(pp)}")
    model = HazardModel(schema, max_years, alpha=scfg["alpha"], seed=seed).fit(
        train_df, pp
    )
    log(
        f"hazard model fitted: iterations {model.clf_.n_iter_.tolist()}, "
        f"converged {model.converged}"
    )

    baseline = pd.DataFrame(
        {
            "k": np.arange(1, max_years + 1),
            "person_periods": np.bincount(pp["k"], minlength=max_years + 1)[1:],
            "defaults": np.bincount(
                pp.loc[pp["outcome"] == DEFAULT, "k"], minlength=max_years + 1
            )[1:],
            "repayments": np.bincount(
                pp.loc[pp["outcome"] == REPAY, "k"], minlength=max_years + 1
            )[1:],
        }
    )
    coef = model.clf_.coef_
    col = {c: i for i, c in enumerate(model.classes_)}
    baseline["duration_logodds_default_vs_none"] = (
        coef[col[DEFAULT], :max_years] - coef[0, :max_years]
    )
    baseline["duration_logodds_repay_vs_none"] = (
        coef[col[REPAY], :max_years] - coef[0, :max_years]
    )
    baseline["evidence"] = "Measured (training window)"
    baseline.to_csv(out_dir / "baseline_hazard.csv", index=False)

    raw5, model_rows, cif_store = {}, [], {}
    blocks_valid: dict[str, np.ndarray] = {}
    strata_valid: dict[str, np.ndarray] = {}
    for w in WINDOWS:
        m = masks[w]
        sub = df[m]
        Fd, Fr = model.cumulative_incidence(sub)
        cif_store[w] = Fd
        raw5[w] = Fd[:, 4]
        h = hist[m]
        valid = h["valid"].to_numpy()
        blocks_valid[w] = df.loc[m, "approval_month"].to_numpy()[valid]
        strata_valid[w] = df.loc[m, "ApprovalFY"].to_numpy()[valid]
        lt = life_table(h, max_years).set_index("k")
        for hz in horizons:
            # Default by horizon among loans with valid timing: fully observed in
            # the primary population (every loan has an exit or reaches 10 years).
            y_h = ((h["event"].to_numpy() == DEFAULT) & (h["time"].to_numpy() <= hz))[
                valid
            ]
            pred_h = Fd[valid, hz - 1]
            auc = roc_auc(y_h.astype(int), pred_h)
            row_ci = {}
            if w != "development":
                # Interval for the horizon AUC: approval-month blocks within year.
                # Replicates with a single class are NaN and are dropped by quantile.
                ci = block_bootstrap(
                    y_h.astype(int),
                    pred_h,
                    blocks_valid[w],
                    _safe_auc,
                    strata=strata_valid[w],
                    replicates=vcfg["replicates"],
                    seed=seed + 7,
                )
                row_ci = {
                    "roc_auc_lo": ci["lo"].iloc[0],
                    "roc_auc_hi": ci["hi"].iloc[0],
                }
            model_rows.append(
                {
                    "window": w,
                    "protocol": PROTOCOL[w],
                    "horizon_years": hz,
                    "events_default_by_horizon": int(y_h.sum()),
                    "loans_with_valid_timing": int(valid.sum()),
                    "observed_cif_default": lt.at[hz, "cif_default"],
                    "predicted_cif_default_mean": float(pred_h.mean()),
                    "observed_cif_repay": lt.at[hz, "cif_repay"],
                    "predicted_cif_repay_mean": float(Fr[valid, hz - 1].mean()),
                    "roc_auc_default_by_horizon": auc,
                    **row_ci,
                    "scores": "raw (uncalibrated)",
                }
            )
        log(f"model CIF: {w}")
    model_cmp = pd.DataFrame(model_rows)
    model_cmp["evidence"] = "Measured"
    model_cmp.to_csv(out_dir / "model_cif_vs_observed.csv", index=False)

    # ---- 6. Five-year cumulative PD: same calibration protocol as the champion --
    sel, cal5 = _calibrate(raw5, df, masks, cfg["calibration"]["methods"])
    windows_metrics = {}
    for w in ("validation", "test", "stress"):
        windows_metrics[w] = metrics(df.loc[masks[w], "y"].to_numpy(), cal5[w])
    scores = pd.concat(
        [
            pd.DataFrame(
                {
                    f"raw_{MODEL_ID}": raw5[w],
                    f"cal_{MODEL_ID}": cal5[w],
                },
                index=np.flatnonzero(masks[w]),
            )
            for w in ("validation", "test", "stress")
        ]
    ).sort_index()
    scores.to_pickle(pred_dir / "hazard_scores.pkl")

    path = root / "models/phase5" / f"{MODEL_ID}.joblib"
    meta = artifacts.save(
        {"model": model, "calibrator": sel["calibrator"]},
        path,
        {
            "model_id": MODEL_ID,
            "training_window": [lo, hi],
            "seed": seed,
            "max_years": max_years,
            "alpha": scfg["alpha"],
            "calibration": sel["chosen"],
            "horizon_calibrated_years": 5,
        },
    )
    registry.upsert(
        root / cfg["experiment"]["registry"],
        {
            "id": MODEL_ID,
            "family": "discrete_time_competing_risks_multinomial_logit",
            "status": "challenger",
            "training_window": [lo, hi],
            "features": schema.to_dict(),
            "params": {"alpha": scfg["alpha"], "max_years": max_years},
            "calibration": sel["chosen"],
            "validation": windows_metrics["validation"],
            "test_exploratory": windows_metrics["test"],
            "stress": windows_metrics["stress"],
            "artifact": str(path.relative_to(root)),
            "artifact_sha256": meta["artifact_sha256"],
            "notes": "Phase 5: five-year cumulative incidence of charge-off from a "
            "discrete-time competing-risks model; same calibration protocol as the "
            "champion; not promoted",
        },
    )

    summary = {
        "model_id": MODEL_ID,
        "as_of_date": str(asof.date()),
        "time_origin": "FirstDisbursementDate",
        "interval": "calendar loan year (start + (k-1) years, start + k years]",
        "events": {
            "1": "charge-off (ChargeOffDate; observed proxy for default)",
            "2": "paid in full (PaidInFullDate; timing distorted, see quality)",
        },
        "max_years": max_years,
        "horizons": horizons,
        "training_window": [lo, hi],
        "training_loans": int(train.sum()),
        "person_period_rows": len(pp),
        "converged": model.converged,
        "iterations": model.clf_.n_iter_.tolist(),
        "invalid_timing_loans": int((~hist["valid"]).sum()),
        "label_identity_max_abs_diff": float(identity["abs_diff_timing_valid"].max()),
        "calibration": {"chosen": sel["chosen"], "oof_log_loss": sel["oof_log_loss"]},
        "five_year_metrics_calibrated": windows_metrics,
        "bootstrap": {
            "replicates": vcfg["replicates"],
            "block": "approval month",
            "strata": "approval year",
        },
        "runtime_seconds": round(time.time() - t0, 1),
        "evidence": "Measured",
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )
    log(f"survival done in {summary['runtime_seconds']} s")
    return summary


def main() -> None:
    run(Path("."))


if __name__ == "__main__":
    main()
