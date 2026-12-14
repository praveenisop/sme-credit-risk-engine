"""Explainability: global contributions, drift of contributions, ablation, leakage screen."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import measured_badge, model_label


def render(bundle) -> None:
    st.title("Explainability")
    measured_badge()
    champ = bundle.champion_id
    st.markdown(
        f"""
Champion: **{model_label(champ)}**. Each prediction is decomposed additively on the log-odds scale:
$\\operatorname{{logit}}(\\text{{PD}}) = \\text{{base}} + \\sum_j \\phi_j$.
For LightGBM, $\\phi_j$ are exact **TreeSHAP** values (computed by LightGBM, `pred_contrib=True`):
the Shapley value of feature $j$ averages its marginal effect over all orderings of the features.
For logistic regression, $\\phi_j$ is the feature's linear term (exact, and equal to its SHAP value
under feature independence). Contributions explain the *raw* model; calibration is a final monotone map.
"""
    )
    ex = bundle.table("reports/phase3/explanations_global.csv")
    ex = ex[ex["feature"] != "base"]
    axis = {
        "mean_abs_contribution": "Mean |contribution| (log-odds)",
        "mean_contribution": "Mean contribution (log-odds)",
        "feature": "",
        "window": "Window",
    }
    st.subheader("Global importance: mean |contribution| (log-odds)")
    fig = px.bar(
        ex,
        x="mean_abs_contribution",
        y="feature",
        color="window",
        barmode="group",
        orientation="h",
        labels=axis,
    )
    fig.update_layout(height=460, yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, width="stretch")

    st.subheader(
        "Mean contribution by window: which features move the score out of time"
    )
    fig2 = px.bar(
        ex,
        x="mean_contribution",
        y="feature",
        color="window",
        barmode="group",
        orientation="h",
        labels=axis,
    )
    fig2.update_layout(height=460)
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        "A feature whose mean contribution changes across windows is pushing the whole cohort's PD "
        "up or down: covariate shift seen through the model."
    )

    st.subheader("Feature ablation (champion family, parameters and window)")
    ab = bundle.table("reports/phase3/ablation.csv")
    st.dataframe(
        ab[
            [
                "variant",
                "val_log_loss_oof_calibrated",
                "delta_val_log_loss_calibrated",
                "delta_val_log_loss_raw",
                "val_roc_auc",
            ]
        ].rename(
            columns={
                "val_log_loss_oof_calibrated": "Val log loss (out-of-fold calibrated)",
                "delta_val_log_loss_calibrated": "Δ calibrated",
                "delta_val_log_loss_raw": "Δ raw",
                "val_roc_auc": "Val ROC-AUC (raw)",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Ranked on out-of-fold calibrated validation log loss (the selection criterion). Positive Δ = the "
        "model is worse without that feature (it helps). Raw Δ is shown for contrast: it is dominated by "
        "the base-rate level, not by what a feature adds. "
        "`add_NaicsSector` is the NAICS inclusion sensitivity: NAICS was excluded from the primary "
        "set because its 'unknown' level proxies the pre-2001 era."
    )

    st.subheader("Leakage screen")
    st.dataframe(
        bundle.table("reports/phase3/leakage_screen.csv"),
        hide_index=True,
        width="stretch",
    )
    st.dataframe(
        bundle.table("reports/phase3/term_roundness_by_outcome.csv"),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "One-feature LightGBM per input. Above 0.80 stops the pipeline. TermInMonths is shown for the "
        "record: only about 9% of defaulted loans carry a whole-year term, against 77–85% of other loans."
    )
