"""Model comparison: registry, finalists with intervals, the full candidate grid."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from views.common import (
    TEST_NOTE,
    WINDOW_LABEL,
    ci,
    measured_badge,
    model_label,
    num,
    results,
)


def render(bundle) -> None:
    st.title("Model comparison")
    measured_badge()
    st.info(TEST_NOTE)
    res = results(bundle)

    st.subheader("Finalists (best candidate per family and training window)")
    window = st.radio(
        "Window", list(WINDOW_LABEL), format_func=WINDOW_LABEL.get, horizontal=True
    )
    rows = []
    for mid, m in res["models"].items():
        w = m["windows"][window]
        c = w["calibrated"]
        rows.append(
            {
                "model": model_label(mid) + (" ★" if mid == res["champion"] else ""),
                "calibration": m["calibration"],
                "ROC-AUC": num(c["roc_auc"]),
                "ROC-AUC 95% CI": ci(w, "roc_auc"),
                "PR-AUC": num(c["pr_auc"]),
                "log loss": num(c["log_loss"], 4),
                "log loss 95% CI": ci(w, "log_loss", 4),
                "Brier": num(c["brier"], 4),
                "cal. intercept": num(c["calibration_intercept"], 2),
                "cal. slope": num(c["calibration_slope"], 2),
                "mean PD": f"{100 * c['mean_predicted']:.1f}%",
                "observed": f"{100 * c['default_rate']:.1f}%",
            }
        )
    if bundle.has("reports/phase3/bayes/summary.json"):
        b = bundle.json("reports/phase3/bayes/summary.json")["windows_calibrated"][
            window
        ]
        rows.append(
            {
                "model": "Bayesian hierarchical · FY1991–2003",
                "calibration": bundle.json("reports/phase3/bayes/summary.json")[
                    "calibration"
                ],
                "ROC-AUC": num(b["roc_auc"]),
                "ROC-AUC 95% CI": "",
                "PR-AUC": num(b["pr_auc"]),
                "log loss": num(b["log_loss"], 4),
                "log loss 95% CI": "",
                "Brier": num(b["brier"], 4),
                "cal. intercept": num(b["calibration_intercept"], 2),
                "cal. slope": num(b["calibration_slope"], 2),
                "mean PD": f"{100 * b['mean_predicted']:.1f}%",
                "observed": f"{100 * b['default_rate']:.1f}%",
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Validation metrics are **out-of-fold calibrated**: each validation year is scored by a calibrator "
        "fitted on the other validation years. ★ = champion (lowest out-of-fold validation log loss). "
        "Intervals: 95% row bootstrap (not computed for the Bayesian challenger). Row bootstrap treats "
        "loans as independent, so intervals are too narrow for statements about future cohorts. "
        "Cal. intercept 0 and slope 1 mean a perfectly calibrated level and spread."
    )

    st.subheader("Calibration choice per finalist (out-of-fold validation log loss)")
    cal_rows = [
        {
            "model": model_label(mid),
            **{k: round(v, 5) for k, v in m["calibration_oof_log_loss"].items()},
            "chosen": m["calibration"],
        }
        for mid, m in res["models"].items()
    ]
    st.dataframe(pd.DataFrame(cal_rows), hide_index=True, width="stretch")

    st.subheader("Every candidate (uncalibrated validation metrics)")
    cand = bundle.table("reports/phase3/candidates.csv")
    fig = px.scatter(
        cand,
        x="val_roc_auc",
        y="val_log_loss",
        color="family",
        symbol="window",
        hover_data=[
            c
            for c in cand.columns
            if c in ("alpha", "num_leaves", "n_estimators", "reg_lambda")
        ],
        labels={
            "val_roc_auc": "Validation ROC-AUC (raw)",
            "val_log_loss": "Validation log loss (raw)",
            "family": "Family",
            "window": "Training window",
        },
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Lower log loss is better. Raw log loss mixes ranking with level; the full-window models "
        "carry the higher pre-2009 default level until calibrated."
    )

    st.subheader("Experiment registry")
    reg = pd.DataFrame(bundle.json("reports/experiments/registry.json"))
    reg["val_log_loss"] = reg["validation"].map(lambda v: v.get("log_loss"))
    reg["val_roc_auc"] = reg["validation"].map(lambda v: v.get("roc_auc"))
    st.dataframe(
        reg[
            [
                "id",
                "family",
                "status",
                "training_window",
                "calibration",
                "val_log_loss",
                "val_roc_auc",
                "notes",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Superseded entries are kept for the audit trail. v1 and v2 contained TermInMonths, "
        "later found to leak the outcome, so their metrics are not comparable."
    )
