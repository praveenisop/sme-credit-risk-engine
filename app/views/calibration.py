"""Calibration analysis: reliability diagrams and calibration by approval year."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from views.common import WINDOW_LABEL, measured_badge, model_label, readable, results


def render(bundle) -> None:
    st.title("Calibration")
    measured_badge()
    st.markdown(
        r"""
A model is **calibrated** when, among loans given PD $p$, a share $p$ defaults. Two summary numbers come
from the regression $\operatorname{logit} P(y=1) = a + b\,\operatorname{logit}(\hat p)$:
the **intercept** $a$ (0 = right average level; negative = predictions too high) and the **slope** $b$
(1 = right spread; below 1 = too extreme).
"""
    )
    res = results(bundle)
    mids = list(res["models"])
    mid = st.selectbox(
        "Model", mids, index=mids.index(res["champion"]), format_func=model_label
    )
    rel = bundle.table("reports/phase3/reliability.csv")
    rel = rel[rel["model"] == mid]

    pred_col, obs_col = "mean_predicted", "observed_rate"
    top = 1.05 * float(rel[[pred_col, obs_col]].to_numpy().max())
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, top],
            y=[0, top],
            mode="lines",
            name="Perfect calibration",
            line=dict(dash="dot", color="grey"),
        )
    )
    for w in WINDOW_LABEL:
        part = rel[rel["window"] == w]
        fig.add_trace(
            go.Scatter(
                x=part[pred_col],
                y=part[obs_col],
                mode="lines+markers",
                name=WINDOW_LABEL[w],
            )
        )
    fig.update_layout(
        xaxis_title="Mean predicted PD (bin)",
        yaxis_title="Observed default rate (bin)",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        height=480,
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Ten bins of predicted PD. Validation curves use out-of-fold calibrated predictions. "
        "Points below the dotted line mean the model predicts more defaults than occurred."
    )

    st.subheader("By approval year")
    by_year = bundle.table("reports/phase3/by_year.csv")
    part = by_year[by_year["model"] == mid]
    long = readable(
        part.melt(
            id_vars=["ApprovalFY"],
            value_vars=[
                "observed_rate",
                "mean_predicted_calibrated",
                "mean_predicted_raw",
            ],
            var_name="series",
            value_name="rate",
        )
    )
    fig2 = px.bar(
        long,
        x="ApprovalFY",
        y="rate",
        color="series",
        barmode="group",
        labels={
            "ApprovalFY": "Approval fiscal year",
            "rate": "Default rate",
            "series": "",
        },
    )
    fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig2, width="stretch")
    st.markdown(
        """
**Reading it.** Within the validation years the default rate keeps falling (FY2009 > FY2010 > FY2011), so
a calibrator fitted on validation is itself out of date by the test years. Calibration fixes the
*level the model was fitted for*; it cannot anticipate a further shift in the base rate. This is why the
test window still shows a gap, and why monitoring (calibration-in-the-large per cohort) matters.
"""
    )
