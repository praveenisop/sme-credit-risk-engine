# ruff: noqa: E501  (markdown report templates contain long prose lines)
"""Markdown reports for the Phase 2 baseline. Aggregate outputs only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from sme_credit.dataset import WINDOW_ORDER


def _pct(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _num(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _ci(ci: dict | None, key: str, digits: int = 4) -> str:
    if ci is None or key not in ci:
        return "not computed"
    return f"[{ci[key]['lo']:.{digits}f}, {ci[key]['hi']:.{digits}f}]"


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out) + "\n"


def write_comparison(comparison: pd.DataFrame, selected: str, out: Path) -> None:
    rows = []
    for _, r in comparison.iterrows():
        rows.append(
            [
                ("**" + r["model"] + "** (selected)")
                if r["model"] == selected
                else r["model"],
                _num(r["val_roc_auc"]),
                _num(r["val_pr_auc"]),
                _num(r["val_brier"], 5),
                _num(r["val_log_loss"], 5),
                _num(r["val_calibration_intercept"]),
                _num(r["val_calibration_slope"]),
                _pct(r["val_mean_predicted"], 2),
                _pct(r["val_default_rate"], 2),
                _num(r["dev_roc_auc"]),
                "yes" if r["converged"] else "NO",
            ]
        )
    text = f"""# Model comparison (Phase 2, validation)

Every candidate is fitted on DEVELOPMENT rows only and scored on VALIDATION rows. The
selection criterion is the lowest validation log loss. Test and stress outcomes were not
used to choose the model. Development ROC-AUC is shown for context only (training data).

`alpha` is the L2 regularisation strength in scikit-learn (alpha = 1/C; alpha = 0 is unpenalised).
`class_weight = balanced` reweights defaults to about half the training weight. It changes
the intercept, so it is expected to hurt probability calibration.

{_table(["Model", "Val ROC-AUC", "Val PR-AUC", "Val Brier", "Val log loss", "Cal. intercept", "Cal. slope", "Val mean predicted", "Val observed rate", "Dev ROC-AUC (train)", "Converged"], rows)}
"""
    out.write_text(text, encoding="utf-8")


def write_evaluation(
    out: Path,
    meta: dict[str, Any],
    results: dict[str, Any],
    cohorts: pd.DataFrame,
    coefficients: pd.DataFrame,
    threshold: float,
    replicates: int,
) -> None:
    sel = meta["selected_model"]
    rows, conf_rows, cal_rows, unseen_rows = [], [], [], []
    for w in WINDOW_ORDER:
        r = results[w]
        m = r["metrics"]
        boot_row = r["bootstrap_row"]
        boot_coh = r["bootstrap_cohort"]
        label = w if w != "development" else "development (training, not evidence)"
        rows.append(
            [
                label,
                f"{m['n']:,}",
                _pct(m["default_rate"], 2),
                f"{_num(m['roc_auc'])} {_ci(boot_row, 'roc_auc')}",
                f"{_num(m['pr_auc'])} {_ci(boot_row, 'pr_auc')}",
                f"{_num(m['brier'], 5)} {_ci(boot_row, 'brier', 5)}",
                f"{_num(m['log_loss'], 5)} {_ci(boot_row, 'log_loss', 5)}",
                f"{_num(m['roc_auc'])} {_ci(boot_coh, 'roc_auc')}",
            ]
        )
        c = r["confusion_at_validation_threshold"]
        conf_rows.append(
            [
                label,
                f"{c['tn']:,}",
                f"{c['fp']:,}",
                f"{c['fn']:,}",
                f"{c['tp']:,}",
                _pct(c["precision"], 2),
                _pct(c["recall"], 2),
                _pct(c["specificity"], 2),
                _pct(c["flagged_share"], 2),
            ]
        )
        cal_rows.append(
            [
                label,
                _pct(m["mean_predicted"], 2),
                _pct(m["default_rate"], 2),
                f"{_num(m['calibration_intercept'])} ",
                f"{_num(m['calibration_slope'])}",
                _ci(boot_row, "calibration_intercept"),
                _ci(boot_row, "calibration_slope"),
            ]
        )
        u = r["unseen_categories"]
        unseen_rows.append(
            [label] + [f"{u[k]:,}" for k in meta["features"]["categorical"]]
        )

    cat_cols = meta["features"]["categorical"]
    coef_rows = [
        [row["feature"], f"{row['coefficient']:+.4f}", f"{row['odds_ratio']:.4f}"]
        for row in coefficients.head(20).to_dict(orient="records")
    ]
    cohort_rows = [
        [
            r["window"],
            r["ApprovalFY"],
            f"{r['rows']:,}",
            f"{r['defaults']:,}",
            _pct(r["observed_rate"], 2),
            _pct(r["mean_predicted"], 2),
            _num(r["roc_auc"]),
        ]
        for r in cohorts.to_dict(orient="records")
    ]
    text = f"""# Baseline evaluation (Phase 2)

Model: `{meta["experiment"]}`. Selected by validation log loss: `{sel["alpha"]:g}`, class_weight `{sel["class_weight"]}`.
Artifact: `{meta["artifact"]}`, SHA-256 `{meta["artifact_sha256"]}`.
Training: development FY1991–FY2008, {meta["training_rows"]:,} rows, {meta["training_defaults"]:,} defaults.

## Decision threshold

Threshold {threshold:.6f}, set on VALIDATION by Youden's J (maximum of sensitivity + specificity − 1). Applied unchanged to the other windows.

## Discrimination and probability quality

Intervals are 95% bootstrap percentiles from {replicates} replicates. "Row" resamples loans; "cohort" resamples whole approval years. Development is not bootstrapped (training data).

{_table(["Window", "Rows", "Default rate", "ROC-AUC (row CI)", "PR-AUC (row CI)", "Brier (row CI)", "Log loss (row CI)", "ROC-AUC (cohort CI)"], rows)}
Primary out-of-time test is FY2012–FY2014 (3 cohorts). Cohort intervals there are wide because there are only three cohorts. Stress (FY2015–FY2016) is informational: its withheld share is above the Phase 1 limit.

## Confusion matrix at the validation threshold

{_table(["Window", "TN", "FP", "FN", "TP", "Precision", "Recall", "Specificity", "Flagged share"], conf_rows)}
Precision = TP/(TP+FP). Recall = TP/(TP+FN). Specificity = TN/(TN+FP). Flagged share = (TP+FP)/N.

## Unseen categories (encoded as all zeros, counted, not hidden)

Rows whose categorical level was not in the training data.

{_table(["Window"] + cat_cols, unseen_rows)}
## Largest coefficients (association, not causation)

Numeric features are standardised after the log transform, so a coefficient is the change in log-odds per one standard deviation. Categorical coefficients are relative to the dropped reference level of each feature.

{_table(["Feature", "Coefficient", "Odds ratio"], coef_rows)}
Intercept (log-odds at the reference levels, standardised inputs): {meta["intercept"]:.4f}

## Per-cohort results

{_table(["Window", "ApprovalFY", "Rows", "Defaults", "Observed rate", "Mean predicted", "ROC-AUC"], cohort_rows)}
Cohort ROC-AUC is shown only where both outcomes occur.
"""
    out.write_text(text, encoding="utf-8")


def write_calibration(out: Path, results: dict[str, Any]) -> None:
    rows = []
    for w in WINDOW_ORDER:
        m = results[w]["metrics"]
        rows.append(
            [
                w,
                _pct(m["mean_predicted"], 2),
                _pct(m["default_rate"], 2),
                _num(m["calibration_intercept"]),
                _num(m["calibration_slope"]),
            ]
        )
    rel_sections = []
    for w in WINDOW_ORDER:
        rel = results[w]["reliability"]
        rel_rows = [
            [
                f"{r['mean_predicted']:.4f}",
                f"{r['observed_rate']:.4f}",
                f"[{r['observed_lo']:.4f}, {r['observed_hi']:.4f}]",
                f"{r['n']:,}",
            ]
            for r in rel
        ]
        rel_sections.append(
            f"### {w}\n\n"
            + _table(
                ["Mean predicted", "Observed rate", "Wilson 95%", "Rows"], rel_rows
            )
        )
    text = f"""# Calibration report (Phase 2, diagnostics only)

No recalibration is applied in Phase 2. Platt scaling and isotonic regression are Phase 4 and will be fitted on validation only.

Calibration-in-the-large: mean predicted vs observed rate. A positive gap means over-prediction.

Calibration intercept and slope come from the recalibration regression logit(y) ~ intercept + slope × logit(p). Perfect calibration is intercept 0, slope 1. Slope below 1 means predictions are too spread out.

{_table(["Window", "Mean predicted", "Observed rate", "Intercept", "Slope"], rows)}
## Reliability tables (quantile bins of predicted probability)

Bins are equal-count quantiles, so each bin has about the same number of loans. Bin width is not constant and the plot is not a formal test. Binning affects ECE estimates; Phase 4 treats this in detail.

{chr(10).join(rel_sections)}
"""
    out.write_text(text, encoding="utf-8")


def write_reports(
    *,
    out_dir: Path,
    meta: dict[str, Any],
    results: dict[str, Any],
    cohorts: pd.DataFrame,
    coefficients: pd.DataFrame,
    comparison: pd.DataFrame,
    threshold: float,
    replicates: int,
) -> None:
    write_comparison(comparison, _selected_name(meta), out_dir / "model_comparison.md")
    write_evaluation(
        out_dir / "baseline_evaluation.md",
        meta,
        results,
        cohorts,
        coefficients,
        threshold,
        replicates,
    )
    write_calibration(out_dir / "calibration_report.md", results)


def _selected_name(meta: dict[str, Any]) -> str:
    sel = meta["selected_model"]
    return f"alpha={float(sel['alpha']):g},class_weight={sel['class_weight']}"
