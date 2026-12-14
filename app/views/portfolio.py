"""Portfolio and cohort analysis: EL back-test, decisions, segments, severity."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import TEST_NOTE, WINDOW_LABEL, measured_badge, readable


def render(bundle) -> None:
    st.title("Portfolio & cohort analysis")
    measured_badge()
    st.info(TEST_NOTE)

    st.subheader("Expected loss vs realised charge-off proxy, by approval year")
    bt = bundle.table("reports/phase4/el_backtest_by_cohort.csv")
    long = readable(
        bt.melt(
            id_vars=["ApprovalFY", "window"],
            value_vars=[
                "expected_loss_rate_gross",
                "realised_loss_rate_proxy",
                "expected_loss_rate_lender",
            ],
            var_name="series",
            value_name="rate",
        )
    )
    fig = px.line(
        long,
        x="ApprovalFY",
        y="rate",
        color="series",
        markers=True,
        labels={
            "ApprovalFY": "Approval fiscal year",
            "rate": "Loss rate",
            "series": "",
        },
    )
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Expected loss uses the calibrated PD, the **Measured** severity proxy and CCF 1 "
        "(**Assumption**). Realised = charge-off amounts of loans that defaulted within five years "
        "÷ approved amounts of the whole cohort (gross of the SBA guarantee). The lender view "
        "removes the guaranteed share (guarantee honoured in full: **Assumption**)."
    )
    st.dataframe(bt, hide_index=True, width="stretch")

    st.subheader("Decision analysis under the configured economics (Assumptions)")
    da = bundle.table("reports/phase4/decision_analysis.csv")
    st.dataframe(da, hide_index=True, width="stretch")
    st.caption(
        "Approve when expected profit > hurdle (lender view). `simulated_realised_profit_total` "
        "applies the economic **Assumptions** to the **observed** outcomes: it is a simulation, not "
        "a measured profit."
    )

    st.subheader("Scenarios (lender view)")
    _, _, scenarios = bundle.risk
    st.dataframe(
        bundle.table("reports/phase4/scenarios.csv"), hide_index=True, width="stretch"
    )
    st.caption(
        "Scenario parameters are **Assumptions**, applied to Measured PDs: "
        + "; ".join(
            f"{k}: PD log-odds shift {v.get('pd_logit_shift', 0.0):+.2f}, LGD add-on "
            f"{v.get('lgd_add', 0.0):+.2f}"
            for k, v in scenarios.items()
        )
        + ". They are sensitivity cases, not calibrated macroeconomic scenarios."
    )

    st.subheader("Segment performance (champion)")
    seg = bundle.table("reports/phase3/segments.csv")
    window = st.radio(
        "Window", ["validation", "test"], format_func=WINDOW_LABEL.get, horizontal=True
    )
    segment = st.selectbox("Segment", sorted(seg["segment"].unique()))
    part = seg[(seg["window"] == window) & (seg["segment"] == segment)]
    fig2 = px.bar(
        readable(
            part.melt(
                id_vars=["level"], value_vars=["observed_rate", "mean_predicted"]
            ),
            "variable",
        ),
        x="level",
        y="value",
        color="variable",
        barmode="group",
        labels={"level": segment, "value": "Default rate", "variable": ""},
    )
    fig2.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig2, width="stretch")
    st.dataframe(part, hide_index=True, width="stretch")
    st.caption("Segments with fewer than 500 loans are not shown.")

    st.subheader("Charge-off severity proxy by cohort")
    st.caption(
        "Charge-off ÷ approved amount for defaulted loans. A **Measured** proxy, not economic LGD: "
        "recoveries, workout costs and discounting are not observed."
    )
    st.dataframe(
        bundle.table("reports/phase4/severity_by_cohort.csv"),
        hide_index=True,
        width="stretch",
    )
