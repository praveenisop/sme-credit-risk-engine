"""Portfolio economics and stress: EL split, concentration, RAROC, stress grid."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import TEST_NOTE, measured_badge

P = "reports/phase5/portfolio/"


def render(bundle) -> None:
    st.title("Portfolio stress & economics")
    measured_badge()
    if not bundle.has(P + "summary.json"):
        st.info("Not Available: the portfolio study is not in the app bundle.")
        return
    st.warning(
        "Each out-of-time window is treated **as if** it were one booked portfolio "
        "(Illustrative framing). Stress shifts are **Illustrative**: they are not "
        "forecasts and are not linked to any macroeconomic scenario. Not IFRS 9."
    )
    st.info(TEST_NOTE)

    st.subheader("Expected loss: gross, guarantee-borne and lender-retained")
    el = bundle.table(P + "el_breakdown.csv")
    long = el.melt(
        id_vars=["window"],
        value_vars=["el_rate_lender", "el_rate_guarantee_borne"],
        var_name="part",
        value_name="rate",
    )
    long["part"] = long["part"].map(
        {
            "el_rate_lender": "Lender-retained",
            "el_rate_guarantee_borne": "Borne by SBA guarantee",
        }
    )
    fig = px.bar(
        long,
        x="window",
        y="rate",
        color="part",
        labels={
            "window": "Window",
            "rate": "Five-year cumulative EL ÷ EAD",
            "part": "",
        },
    )
    fig.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Bar height = gross EL rate (PD **Measured** model output × severity proxy "
        "**Measured** × EAD = approved amount, CCF 1 **Assumption**). The split assumes "
        "the guarantee is honoured in full (**Assumption**). The realised charge-off "
        "rate (gross, **Measured** proxy) is in the table."
    )
    st.dataframe(el, hide_index=True, width="stretch")

    st.subheader("Stress grid (validation window)")
    grid = bundle.table(P + "stress_grid.csv")
    honoured = st.select_slider(
        "Share of the SBA guarantee honoured (Assumption)",
        options=sorted(grid["guarantee_honoured"].unique()),
        value=1.0,
    )
    g = grid[grid["guarantee_honoured"] == honoured]
    pivot = g.pivot_table(
        index="pd_logit_shift", columns="lgd_add", values="el_rate_lender"
    )
    fig2 = px.imshow(
        pivot,
        text_auto=".2%",
        color_continuous_scale="Blues",
        labels={"x": "LGD add-on", "y": "PD log-odds shift", "color": "Lender EL rate"},
        aspect="auto",
    )
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        "A log-odds shift of +0.5 multiplies every borrower's odds of charge-off by "
        "e^0.5 ≈ 1.65. **Illustrative** sensitivities, not scenarios with probabilities."
    )

    st.subheader("Concentration")
    st.dataframe(
        bundle.table(P + "concentration.csv"), hide_index=True, width="stretch"
    )
    st.caption(
        "HHI = Σ share² of EAD (1/n for equal shares). Effective groups = 1/HHI. "
        "Approval-year concentration reflects the window design, not a lending choice."
    )

    st.subheader("Risk-adjusted return by PD decile")
    dec = bundle.table(P + "decile_economics.csv")
    fig3 = px.line(
        dec,
        x="pd_decile",
        y="median_raroc",
        color="window",
        markers=True,
        labels={"pd_decile": "PD decile (1 = safest)", "median_raroc": "Median RAROC"},
    )
    fig3.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig3, width="stretch")
    summ = bundle.json(P + "summary.json")
    st.caption(
        "RAROC = (income − expected loss − costs) ÷ (capital ratio × EAD), per year. "
        f"Pricing, costs and the {summ['economics']['capital_ratio']:.0%} capital ratio "
        "are **Assumptions** (`configs/risk.toml`), not any lender's economics."
    )
    with st.expander("EL by segment"):
        st.dataframe(
            bundle.table(P + "segment_el.csv"), hide_index=True, width="stretch"
        )
    with st.expander("What the data cannot provide (Not Available)"):
        st.dataframe(
            bundle.table(P + "not_available.csv"), hide_index=True, width="stretch"
        )
