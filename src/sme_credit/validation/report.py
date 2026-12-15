"""Internal validation report: docs/validation_report.md, built from artefacts only.

Every number in the report is read from a generated file (named beside each table);
nothing is typed by hand. Where an input is missing, the report says Not Available.

Run (after the validation, survival and Bayes v2 runs):
    uv run --locked python -c "from pathlib import Path; from sme_credit.validation import report; report.write(Path('.'))"
or via ``python -m sme_credit.validation.run``, which calls it at the end.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

NA = "Not Available"
OOT = ("validation", "test", "stress")


# ----------------------------------------------------------------------------- io
def _json(path: Path) -> dict | None:
    return json.loads(path.read_text("utf-8")) if path.exists() else None


def _csv(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


def _f(x: Any, d: int = 3) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return NA
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    return f"{float(x):.{d}f}"


def _pct(x: Any, d: int = 1) -> str:
    return NA if x is None or pd.isna(x) else f"{100 * float(x):.{d}f}%"


def _table(frame: pd.DataFrame, fmt: dict[str, Any] | None = None) -> str:
    fmt = fmt or {}
    cols = list(frame.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in frame.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c in fmt:
                cells.append(fmt[c](v))
            elif isinstance(v, float):
                cells.append(_f(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ----------------------------------------------------------------- rating rules
def _band(value: float, low: float, medium: float, higher_is_better: bool) -> str:
    if value is None or not np.isfinite(value):
        return "NOT RATED"
    if higher_is_better:
        return "LOW" if value >= low else "MEDIUM" if value >= medium else "HIGH"
    return "LOW" if value < low else "MEDIUM" if value < medium else "HIGH"


def _inside(values: list[float], bounds: list[float]) -> bool:
    return all(bounds[0] <= v <= bounds[1] for v in values)


ORDER = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "NOT RATED": 3}


def rate(evidence: dict[str, Any], rules: dict[str, Any]) -> pd.DataFrame:
    """Model-risk rating per dimension from measured evidence and stated rules."""
    rows = []
    gates_ok = evidence.get("gates_all_passed")
    withheld = evidence.get("withheld_share")
    limit = rules["withheld_share_high"]  # required: set in configs/hardening.toml
    pif = evidence.get("pif_batch_share")
    rows.append(
        {
            "dimension": "Data and target",
            "evidence": f"required data gates passed: {gates_ok}; outcome withheld for "
            f"{_pct(withheld)} of eligible loans (limit {_pct(limit)}); "
            "target is a charge-off proxy; paid-in-full batch dates on "
            f"{_pct(pif)} of PIF rows (affects the survival analysis only)",
            "rule": "gates fail or withheld share above the limit: HIGH; otherwise "
            "MEDIUM, because the charge-off target is a proxy",
            "rating": "NOT RATED"
            if withheld is None
            else ("HIGH" if (not gates_ok or withheld > limit) else "MEDIUM"),
        }
    )
    leak = evidence.get("max_single_feature_auc")
    limit = evidence.get("leakage_limit")
    rows.append(
        {
            "dimension": "Feature leakage",
            "evidence": f"max single-feature validation ROC-AUC {_f(leak)} "
            f"(limit {_f(limit, 2)}); TermInMonths excluded",
            "rule": "any primary feature above the limit: HIGH, else LOW",
            "rating": "NOT RATED"
            if leak is None
            else ("HIGH" if leak > limit else "LOW"),
        }
    )
    lo = evidence.get("auc_lower_min")
    rows.append(
        {
            "dimension": "Discrimination",
            "evidence": f"lowest 95% lower bound of out-of-time ROC-AUC {_f(lo)}",
            "rule": f">= {rules['auc_low']}: LOW; >= {rules['auc_medium']}: MEDIUM; else HIGH",
            "rating": _band(lo, rules["auc_low"], rules["auc_medium"], True),
        }
    )
    oe = evidence.get("oe_by_window", {})
    vals = list(oe.values())
    cal = (
        "NOT RATED"
        if not vals
        else "LOW"
        if _inside(vals, rules["oe_low"])
        else "MEDIUM"
        if _inside(vals, rules["oe_medium"])
        else "HIGH"
    )
    rows.append(
        {
            "dimension": "Calibration (out of time)",
            "evidence": "O/E " + ", ".join(f"{w} {_f(v, 2)}" for w, v in oe.items()),
            "rule": f"all in {rules['oe_low']}: LOW; all in {rules['oe_medium']}: "
            "MEDIUM; else HIGH",
            "rating": cal,
        }
    )
    psi = evidence.get("max_feature_psi")
    rows.append(
        {
            "dimension": "Stability (population drift)",
            "evidence": f"max feature PSI {_f(psi, 2)} ({evidence.get('max_psi_feature', NA)})",
            "rule": f"< {rules['psi_low']}: LOW; < {rules['psi_medium']}: MEDIUM; else HIGH",
            "rating": _band(psi, rules["psi_low"], rules["psi_medium"], False),
        }
    )
    width = evidence.get("auc_width_validation")
    rows.append(
        {
            "dimension": "Estimation uncertainty",
            "evidence": f"validation ROC-AUC 95% interval width {_f(width)}",
            "rule": f"< {rules['auc_width_low']}: LOW; < {rules['auc_width_medium']}: "
            "MEDIUM; else HIGH",
            "rating": _band(
                width, rules["auc_width_low"], rules["auc_width_medium"], False
            ),
        }
    )
    out = pd.DataFrame(rows)
    rated = [r for r in out["rating"] if r != "NOT RATED"]
    overall = max(rated, key=ORDER.get) if rated else "NOT RATED"
    out.attrs["overall"] = overall
    return out


# -------------------------------------------------------------------- the report
def _evidence(root: Path, champ: str, rules_cfg: dict) -> dict[str, Any]:
    v = root / "reports/phase5/validation"
    ev: dict[str, Any] = {}
    gates = _json(root / "reports/phase1/validation_gates.json")
    ev["gates_all_passed"] = None if gates is None else gates["all_required_passed"]
    leak = _csv(root / "reports/phase3/leakage_screen.csv")
    if leak is not None:
        prim = leak[leak["note"].astype(str).str.contains("primary")]
        ev["max_single_feature_auc"] = float(prim["validation_roc_auc"].max())
    exp = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    ev["leakage_limit"] = exp["leakage"]["single_feature_auc_limit"]
    boot = _csv(v / "bootstrap_intervals.csv")
    if boot is not None:
        b = boot[
            (boot["model"] == champ)
            & (boot["metric"] == "roc_auc")
            & (boot["scheme"] == "approval_month_blocks_refit_calibrator")
        ].set_index("window")
        ev["auc_lower_min"] = float(b["lo"].min())
        if "validation" in b.index:
            ev["auc_width_validation"] = float(
                b.at["validation", "hi"] - b.at["validation", "lo"]
            )
    met = _csv(v / "metrics.csv")
    if met is not None:
        m = met[(met["model"] == champ) & (met["score"] == "cal")].set_index("window")
        ev["oe_by_window"] = {
            w: float(m.at[w, "oe_ratio"]) for w in OOT if w in m.index
        }
    drift = _csv(root / "reports/phase3/drift_features.csv")
    if drift is not None:
        top = drift.loc[drift["psi_vs_training"].idxmax()]
        ev["max_feature_psi"] = float(top["psi_vs_training"])
        ev["max_psi_feature"] = f"{top['feature']}, {top['window']}"
    lab = _json(root / "data/interim/labels_summary.json")
    if lab is not None:
        scen = lab["scenarios"]["primary_5y"]
        withheld = scen["reasons"]["excluded_outcome_withheld"]
        ev["withheld_share"] = withheld / (scen["included"] + withheld)
        pif = lab["pif_batch_check"]
        ev["pif_batch_share"] = (
            pif["pif_on_2005-05-31"] + pif["pif_on_2005-07-31"]
        ) / pif["pif_rows"]
    return ev


def build(root: Path) -> str:
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    v = root / "reports/phase5/validation"
    s = root / "reports/phase5/survival"
    vsum = _json(v / "summary.json")
    if vsum is None:
        raise FileNotFoundError("run sme_credit.validation.run first")
    champ = vsum["champion"]
    res = _json(root / "reports/phase3/results.json")
    labels = _json(root / "data/interim/labels_summary.json")
    gates = _json(root / "reports/phase1/validation_gates.json")
    met = _csv(v / "metrics.csv")
    boot = _csv(v / "bootstrap_intervals.csv")
    paired = _csv(v / "paired_differences.csv")
    skill = _csv(v / "brier_skill.csv")
    yearly = _csv(v / "yearly.csv")
    seg = _csv(v / "segment_calibration.csv")
    rel = _csv(v / "reliability.csv")
    thr = _csv(v / "thresholds.csv")
    tws = _csv(v / "training_window_sensitivity.csv")
    repro = _csv(v / "reproduction_check.csv")
    leak = _csv(root / "reports/phase3/leakage_screen.csv")
    abl = _csv(root / "reports/phase3/ablation.csv")
    drift = _csv(root / "reports/phase3/drift_features.csv")
    dscore = _csv(root / "reports/phase3/drift_score.csv")
    ident = _csv(s / "label_identity_check.csv")
    pifq = _csv(s / "pif_timing_quality.csv")
    exs = _csv(s / "exempt_sensitivity.csv")
    bsum = _json(root / "reports/phase5/bayes_v2/summary.json")

    ev = _evidence(root, champ, hcfg["model_risk"])
    rating = rate(ev, hcfg["model_risk"])
    out: list[str] = []
    w = out.append

    w("# Internal validation report: SBA 7(a) five-year charge-off models\n")
    w(
        "Generated by `sme_credit.validation.report` from artefacts under `reports/`. "
        "Every number is **Measured** (produced by a run in this repository) unless "
        "labelled otherwise. This is internal evaluation within this project, not an "
        "external or independent validation by anyone other than the developer. It is "
        "a learning-project evaluation of models built on public US SBA 7(a) data. It is "
        "**not** a regulatory validation, it does not "
        "establish IFRS 9 compliance, and it says nothing about UK or German SME "
        "lending or about any specific lender's portfolio.\n"
    )
    w(
        f"**Champion under review:** `{champ}` (unchanged since Phase 3). "
        f"**Overall model-risk rating: {rating.attrs['overall']}** (rule-based; section 9).\n"
    )
    w("**Evaluation protocol per window**\n")
    w(
        _table(
            pd.DataFrame(
                [{"window": k, "protocol": p} for k, p in vsum["protocol"].items()]
            )
        )
    )
    w(
        "\nThe FY2012–2014 window was inspected during the Phase 2 diagnosis. It is "
        "reported as **exploratory**, not as an untouched holdout. No untouched holdout "
        "remains in this dataset.\n"
    )
    if repro is not None:
        w(
            f"**Reproduction check.** All stored models were rescored from their saved "
            f"artefacts: {int(repro['match'].sum())} of {len(repro)} stored metrics "
            f"reproduced (max absolute difference {_f(repro['abs_diff'].max(), 2)}). "
            "Source: `reports/phase5/validation/reproduction_check.csv`.\n"
        )

    # 1 ------------------------------------------------------------------------
    w("## 1. Data and target validity\n")
    if gates is not None:
        n_req = sum(g["required"] for g in gates["gates"])
        n_ok = sum(g["passed"] for g in gates["gates"] if g["required"])
        w(
            f"- Phase 1 data gates: {n_ok} of {n_req} required gates passed "
            "(`reports/phase1/validation_gates.json`): sample hash, row count, "
            "specification hash and column checks against the manifest."
        )
    w(
        "- **Target.** Charge-off within five years of first disbursement "
        "(`ChargeOffDate <= FirstDisbursementDate + 5 years`). `ChargeOffDate` is an "
        "**observed proxy** for the economic default date: charge-off is an accounting "
        "event that follows delinquency by an unknown lag."
    )
    if ident is not None:
        w(
            f"- **Label/timing consistency.** A survival construction (loan-"
            f"year intervals, section 3) reproduces the label rate in every window: "
            f"max |CIF(5y) − label rate| = {_f(ident['abs_diff_timing_valid'].max(), 6)} "
            "among loans with valid timing (`reports/phase5/survival/label_identity_check.csv`)."
        )
    if labels is not None:
        prim = labels["scenarios"]["primary_5y"]["reasons"]
        w(
            f"- **Exclusions (all approval years, full file).** Not exposed (cancelled or "
            f"commitment) {_f(prim['excluded_not_exposed'])}; horizon incomplete "
            f"{_f(prim['excluded_horizon_incomplete'])}; outcome withheld (`EXEMPT`) "
            f"{_f(prim['excluded_outcome_withheld'])}; no start date "
            f"{_f(prim['excluded_no_start_date'])}; charge-off date missing or anomalous "
            f"{_f(prim['excluded_chargeoff_no_date'] + prim['excluded_chargeoff_after_asof'] + prim['excluded_chargeoff_before_start'])} "
            "(`data/interim/labels_summary.json`, aggregate counts)."
        )
        pb = labels["pif_batch_check"]
        w(
            f"- **Repayment dates.** {_f(pb['pif_on_2005-05-31'] + pb['pif_on_2005-07-31'])} of "
            f"{_f(pb['pif_rows'])} paid-in-full dates fall on two 2005 batch dates. They do "
            "not affect the five-year default label but do distort repayment timing "
            "(section 3)."
        )
    w("")

    # 2 ------------------------------------------------------------------------
    w("## 2. Feature availability and leakage\n")
    w(
        "Eight approval-time features: `GrossApproval`, `SBAGuaranteedApproval` (log), "
        "`RevolverStatus`, `ProcessingMethod`, `BorrState`, `ProjectState`, "
        "`BusinessType`, `FranchiseStatus`. Availability at approval is documented in "
        "`docs/feature_availability.md`.\n"
    )
    if leak is not None:
        lk = leak.sort_values("validation_roc_auc", ascending=False).head(10)
        w(
            "Single-feature screen (one-feature model, validation ROC-AUC; "
            "`reports/phase3/leakage_screen.csv`):\n"
        )
        w(_table(lk[["feature", "validation_roc_auc", "note"]]))
        w(
            f"\n`TermInMonths` is excluded: it behaves like an outcome-revised field "
            f"(single-feature AUC above the stop limit of {ev['leakage_limit']}). "
            "Residual risk: other fields may be revised after approval in ways this "
            "screen cannot detect; the data has no field-level audit trail.\n"
        )
    if abl is not None:
        a = abl[["variant", "val_roc_auc", "delta_val_log_loss_calibrated"]].copy()
        w(
            "Ablation (drop one feature, refit; validation; `reports/phase3/ablation.csv`). "
            "Positive delta = log loss worse without the feature:\n"
        )
        w(_table(a, {"delta_val_log_loss_calibrated": lambda x: _f(x, 5)}))
        w("")

    # 3 ------------------------------------------------------------------------
    w("## 3. Sampling, censoring and event timing\n")
    if res is not None:
        m = res["models"][champ]
        w(
            f"- Champion training window FY{m['training_window'][0]}–"
            f"{m['training_window'][1]}: {_f(m['training_rows'])} loans, default rate "
            f"{_pct(m['training_rate'])}."
        )
    w(
        "- The modelling sample holds **resolved** loans (paid in full or charged off) "
        "whose five-year horizon is complete. Loans with withheld outcomes (`EXEMPT`) are "
        "excluded, so recent cohorts are a selected subset; the stress window fails the "
        "withheld-share maturity limit and is descriptive only."
    )
    if exs is not None:
        e5 = exs[exs["horizon_years"] == 5]
        w(
            "\nSensitivity: adding `EXEMPT` loans, right-censored at the data date "
            "(**Assumption**: event-free until then), five-year cumulative incidence "
            "of charge-off (`reports/phase5/survival/exempt_sensitivity.csv`):\n"
        )
        w(
            _table(
                e5[
                    [
                        "window",
                        "primary_loans",
                        "exempt_loans_added",
                        "exempt_share",
                        "cif_default_primary",
                        "cif_default_with_exempt_censored",
                    ]
                ],
                {
                    "exempt_share": _pct,
                    "cif_default_primary": lambda x: _f(x, 4),
                    "cif_default_with_exempt_censored": lambda x: _f(x, 4),
                },
            )
        )
    if pifq is not None:
        w(
            "\nRepayment-date quality (`reports/phase5/survival/pif_timing_quality.csv`):\n"
        )
        w(
            _table(
                pifq[
                    [
                        "window",
                        "pif_loans",
                        "pif_on_2005_batch_dates",
                        "pif_batch_share",
                        "pif_month_end_share",
                        "pif_timing_invalid",
                    ]
                ],
                {"pif_batch_share": _pct, "pif_month_end_share": _pct},
            )
        )
        w(
            "\nRepayment timing before 2005 is not interpretable as a loan-level event "
            "date. Because the primary population has no censoring before ten years, the "
            "cumulative incidence of **default** does not depend on recorded repayment "
            "dates (identity in section 1); repayment-hazard estimates do."
        )
    w("")

    # 4 ------------------------------------------------------------------------
    w("## 4. Discrimination\n")
    if met is not None:
        cal = met[met["score"] == "cal"]
        piv = cal.pivot_table(index="model", columns="window", values="roc_auc")[
            list(OOT)
        ]
        w("ROC-AUC, calibrated scores (`metrics.csv`):\n")
        w(_table(piv.reset_index()))
        piv = cal.pivot_table(index="model", columns="window", values="pr_auc")[
            list(OOT)
        ]
        w("\nPR-AUC (base rate = default rate of the window):\n")
        w(_table(piv.reset_index()))
    if boot is not None:
        b = boot[
            (boot["metric"] == "roc_auc")
            & (boot["scheme"] == "approval_month_blocks_refit_calibrator")
        ]
        b = b.pivot_table(
            index=["model", "window"], columns="metric", values=["lo", "hi"]
        )
        b.columns = [f"{m}_{s}" for s, m in b.columns]
        b = b.reset_index()[["model", "window", "roc_auc_lo", "roc_auc_hi"]]
        w(
            "\n95% block-bootstrap intervals for ROC-AUC: approval-month blocks resampled "
            "within approval year, with the calibrator refit in every replicate (out-of-fold "
            "calibration on validation changes the score ordering across years, so AUC is not "
            "invariant to it). PR-AUC intervals are not reported: the refit scheme does not "
            f"cover PR-AUC. {vsum['replicates']} replicates (`bootstrap_intervals.csv`; "
            "approval-year blocks are compared in section 7):\n"
        )
        w(_table(b))
    if paired is not None and len(paired):
        w(
            f"\nPaired differences, challenger − `{champ}`, same resampled loans "
            "(`paired_differences.csv`). Lower log loss/Brier and higher ROC-AUC are better; "
            "an interval excluding zero indicates a difference beyond resampling noise:\n"
        )
        w(
            _table(
                paired[["model", "window", "metric", "difference", "lo", "hi"]],
                {
                    "difference": lambda x: _f(x, 4),
                    "lo": lambda x: _f(x, 4),
                    "hi": lambda x: _f(x, 4),
                },
            )
        )
    if thr is not None:
        w(
            "\nThreshold performance of the champion. Cut-offs are fixed on validation "
            "(reject the riskiest 5/10/20%) and applied unchanged out of time "
            "(`thresholds.csv`):\n"
        )
        w(
            _table(
                thr[
                    [
                        "window",
                        "validation_reject_share",
                        "cutoff_pd",
                        "reject_rate",
                        "default_capture",
                        "precision",
                        "lift",
                        "approved_default_rate",
                    ]
                ],
                {
                    "validation_reject_share": _pct,
                    "reject_rate": _pct,
                    "default_capture": _pct,
                    "precision": _pct,
                    "approved_default_rate": _pct,
                    "cutoff_pd": lambda x: _f(x, 4),
                },
            )
        )
        w(
            "\nA fixed cut-off does not hold a fixed reject rate out of time: when the "
            "score distribution shifts, the share of loans above the cut-off moves with it."
        )
    w("")

    # 5 ------------------------------------------------------------------------
    w("## 5. Calibration\n")
    if met is not None:
        c = met[(met["score"] == "cal")][
            [
                "model",
                "window",
                "observed_rate",
                "mean_pd",
                "oe_ratio",
                "citl",
                "calibration_slope",
                "brier",
                "log_loss",
            ]
        ]
        w(
            "Calibration-in-the-large (CITL: intercept of an offset logistic model, slope "
            "fixed at 1; 0 is perfect) and calibration slope (1 is perfect). Validation "
            "scores are leave-one-approval-year-out; test and stress use the calibrator "
            "fitted on all validation years (`metrics.csv`):\n"
        )
        w(_table(c, {"observed_rate": _pct, "mean_pd": _pct}))
    if boot is not None:
        b = boot[
            (boot["model"] == champ)
            & boot["metric"].isin(["citl", "calibration_slope", "oe_ratio"])
            & boot["scheme"].isin(
                [
                    "approval_month_blocks_refit_calibrator",
                    "approval_month_blocks_by_year",
                ]
            )
        ]
        w(
            "\nChampion calibration intervals, approval-month block bootstrap. The "
            "**refit** scheme re-estimates the calibrator in every replicate (primary). "
            "The **fixed** scheme holds the calibration map at its full-sample fit and "
            "understates uncertainty (sensitivity only). Neither includes re-estimation "
            "of the LightGBM model itself:\n"
        )
        w(_table(b[["window", "metric", "scheme", "lo", "hi"]]))
    if rel is not None:
        r = (
            rel[rel["model"] == champ]
            .groupby("window")["inside_interval"]
            .agg(["sum", "size"])
        )
        w(
            "\nReliability: deciles of predicted PD whose mean PD lies inside the 95% "
            "approval-month block-bootstrap interval of the observed rate "
            "(`reliability.csv`; naive Wilson columns assume independent loans and are "
            "not used): "
            + "; ".join(
                f"{win} {int(x['sum'])}/{int(x['size'])}" for win, x in r.iterrows()
            )
            + "."
        )
    if skill is not None:
        sk = skill[skill["model"] == champ][
            ["window", "benchmark", "feasible_forecast", "brier_skill_score"]
        ]
        w(
            "\nBrier skill score, 1 − Brier(model)/Brier(benchmark). Benchmarks: training "
            "prior (feasible), last matured cohort t−6 (feasible), the window's own "
            "observed rate (**not** feasible; isolates ranking skill) (`brier_skill.csv`):\n"
        )
        w(_table(sk, {"brier_skill_score": lambda x: _f(x, 4)}))
    if seg is not None:
        sc = seg[(seg["model"] == champ)]
        shown = sc[~sc["suppressed"].astype(bool)]
        flagged = shown[
            (shown["mean_pd"] < shown["observed_lo"])
            | (shown["mean_pd"] > shown["observed_hi"])
        ]
        w(
            f"\nSegment calibration: {len(sc)} segment-window cells, "
            f"{int(sc['suppressed'].astype(bool).sum())} suppressed (fewer than "
            f"{hcfg['validation']['min_segment_loans']} loans or "
            f"{hcfg['validation']['min_segment_defaults']} defaults), {len(flagged)} of "
            f"{len(shown)} reported cells have a mean PD outside the 95% interval of the "
            "observed rate. Largest relative misses (`segment_calibration.csv`):\n"
        )
        top = flagged.assign(abs_log_oe=np.abs(np.log(flagged["oe_ratio"])))
        top = top.sort_values("abs_log_oe", ascending=False).head(12)
        w(
            _table(
                top[
                    [
                        "window",
                        "segment",
                        "level",
                        "loans",
                        "observed_rate",
                        "mean_pd",
                        "oe_ratio",
                    ]
                ],
                {"observed_rate": _pct, "mean_pd": _pct},
            )
        )
    w("")

    # 6 ------------------------------------------------------------------------
    w("## 6. Stability\n")
    if yearly is not None:
        y = yearly[yearly["model"] == champ]
        w("Champion by approval year (`yearly.csv`):\n")
        w(
            _table(
                y[
                    [
                        "window",
                        "ApprovalFY",
                        "n",
                        "observed_rate",
                        "observed_lo",
                        "observed_hi",
                        "mean_pd",
                        "oe_ratio",
                        "roc_auc",
                    ]
                ],
                {
                    "observed_rate": _pct,
                    "observed_lo": _pct,
                    "observed_hi": _pct,
                    "mean_pd": _pct,
                },
            )
        )
        if len(y):
            vy = y[y["window"] == "validation"]["oe_ratio"]
            w(
                f"\nWithin validation the yearly O/E ranges from {_f(vy.min(), 2)} to "
                f"{_f(vy.max(), 2)}: the pooled window O/E near 1 averages over year-level "
                "miscalibration that a single calibrator cannot remove."
            )
    if drift is not None:
        w(
            "\nFeature drift versus the training window, PSI (`reports/phase3/drift_features.csv`). "
            "PSI above 0.25 conventionally indicates a major shift:\n"
        )
        d = drift.pivot_table(
            index="feature", columns="window", values="psi_vs_training"
        )
        w(
            _table(
                d[[c for c in OOT if c in d.columns]].reset_index(),
                {c: lambda x: _f(x, 3) for c in OOT},
            )
        )
    if dscore is not None:
        w(
            "\nScore PSI versus training: "
            + "; ".join(
                f"{r['window']} {_f(r['score_psi_vs_training'])}"
                for _, r in dscore.iterrows()
            )
            + "."
        )
    if tws is not None:
        t = tws[tws["window"].isin(OOT)][
            [
                "model",
                "training_window",
                "window",
                "calibration",
                "log_loss",
                "roc_auc",
                "mean_pd",
                "observed_rate",
            ]
        ]
        w(
            "\n\nTraining-window sensitivity (FY1991–2003 versus FY1991–2008), calibrated "
            "(`training_window_sensitivity.csv`):\n"
        )
        w(_table(t, {"mean_pd": _pct, "observed_rate": _pct}))
    w("")

    # 7 ------------------------------------------------------------------------
    w("## 7. Uncertainty\n")
    if boot is not None:
        b = boot[
            (boot["model"] == champ) & (boot["metric"].isin(["roc_auc", "log_loss"]))
        ]
        b = b.assign(width=b["hi"] - b["lo"])
        w(
            "Interval width by resampling scheme, champion. The refit scheme adds "
            "calibrator estimation uncertainty to the fixed-calibrator month blocks. The "
            "fixed scheme is shown for comparison only: it holds the map fixed and understates "
            "uncertainty. Month blocks keep loans "
            "approved together in the same replicate, so within-month correlation is "
            "carried into the interval, unlike a loan-level bootstrap. Year blocks would "
            "carry year-level shocks, but with only 2–3 years per window they are "
            "unreliable in either direction: wide where the years differ (validation: "
            "default rates fall from FY2009 to FY2011) and spuriously narrow where they "
            "are similar. Neither scheme measures uncertainty about future economic "
            "regimes:\n"
        )
        b = b.assign(blocks=b["blocks"].astype(int))
        w(_table(b[["window", "metric", "scheme", "lo", "hi", "width", "blocks"]]))
    if bsum is not None:
        ps = bsum.get("prior_sensitivity", {})
        rows = []
        for name, info in ps.items():
            d = info.get("diagnostics", {})
            smp = info.get("sampler", {})
            rows.append(
                {
                    "prior": name,
                    "max_r_hat": d.get("max_r_hat"),
                    "min_ess_bulk": d.get("min_ess_bulk"),
                    "divergences": smp.get("divergences"),
                    "bfmi_min": smp.get("bfmi_min"),
                    "converged": info.get("verdict", {}).get("converged"),
                }
            )
        if rows:
            w(
                "\nBayesian hierarchical model v2 (parameter uncertainty; "
                "`reports/phase5/bayes_v2/summary.json`). Convergence rule: R-hat < "
                f"{hcfg['bayes_v2']['rhat_limit']}, bulk and tail ESS >= "
                f"{hcfg['bayes_v2']['ess_bulk_min']}, no divergences, BFMI >= 0.3:\n"
            )
            w(
                _table(
                    pd.DataFrame(rows),
                    {
                        "max_r_hat": lambda x: _f(x, 4),
                        "min_ess_bulk": lambda x: _f(x, 0),
                        "bfmi_min": lambda x: _f(x, 2),
                    },
                )
            )
            w(f"\nPromotion: {bsum.get('promotion', NA)}.")
    w("")

    # 8 ------------------------------------------------------------------------
    w("## 8. Limitations\n")
    for line in [
        "US SBA 7(a) data only. No claim of transfer to UK or German SME lending or to any lender's portfolio.",
        "The target is a charge-off proxy; the economic default date and loss are not observed.",
        "The FY2012–2014 test window was inspected before final modelling; no untouched holdout remains.",
        "Recent cohorts are selected by resolution (withheld outcomes excluded); stress-window results are descriptive.",
        "Approval-year block intervals rest on 2–3 blocks per window and understate uncertainty about future economic regimes; month-block intervals do not capture year-level shocks fully either.",
        "`ProcessingMethod` drifts sharply (new programme codes). The champion (LightGBM) receives categories unseen in training as missing values, routed by the learned direction; this treatment is not separately validated.",
        "Calibration is fitted on FY2009–2011. Out-of-time calibration depends on the default-rate level of future cohorts, which this data cannot forecast.",
        "Model-risk thresholds in section 9 are a stated heuristic set after Phase 3 results were known.",
        "No IFRS 9 compliance, regulatory approval or production validation is claimed.",
    ]:
        w(f"- {line}")
    w("")

    # 9 ------------------------------------------------------------------------
    w("## 9. Overall model-risk assessment\n")
    w(
        "Ratings follow fixed rules in `configs/hardening.toml` `[model_risk]`. The "
        "overall rating is the worst dimension. The rules are a learning-project "
        "heuristic, not a supervisory standard.\n"
    )
    w(_table(rating))
    w(
        f"\n**Overall: {rating.attrs['overall']}.** Fit for: research and illustration "
        "of credit-risk methods on public data. Not fit for: credit decisions, "
        "provisioning or capital without re-development and external validation on "
        "the lender's own data.\n"
    )
    w(
        "Sign-off: see `docs/validation_signoff_template.md` (unsigned; no reviewer has "
        "signed this report).\n"
    )
    return "\n".join(out) + "\n"


def model_risk(root: Path) -> dict[str, Any]:
    """The section 9 rating as data (for the app), from the same rules and evidence."""
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    vsum = _json(root / "reports/phase5/validation/summary.json")
    champ = vsum["champion"]
    rating = rate(_evidence(root, champ, hcfg["model_risk"]), hcfg["model_risk"])
    return {
        "champion": champ,
        "overall": rating.attrs["overall"],
        "dimensions": rating.to_dict(orient="records"),
        "rules": hcfg["model_risk"],
        "evidence": "Rule-based rating of Measured evidence; rules are an Assumption",
    }


def write(root: Path) -> Path:
    path = root / "docs/validation_report.md"
    path.write_text(build(root), encoding="utf-8")
    (root / "reports/phase5/validation/model_risk.json").write_text(
        json.dumps(model_risk(root), indent=2) + "\n", encoding="utf-8"
    )
    return path
