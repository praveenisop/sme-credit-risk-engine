"""Survival and competing risks: cumulative incidence of charge-off and repayment."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import WINDOW_LABEL, measured_badge

S = "reports/phase5/survival/"


def render(bundle) -> None:
    st.title("Survival & competing risks")
    measured_badge()
    if not bundle.has(S + "summary.json"):
        st.info("Not Available: the survival study is not in the app bundle.")
        return
    summ = bundle.json(S + "summary.json")
    st.markdown(
        r"""
Loan time starts at **first disbursement**. Loan year $k$ is the interval
(start + $(k-1)$ years, start + $k$ years]. Each year a loan can **charge off**
(observed proxy for default), **repay in full**, or neither. With cause-specific
hazards $h_d(k)$ and $h_r(k)$, the probability of charge-off by year $H$ is the
cumulative incidence
$F_d(H)=\sum_{k\le H} S(k-1)\,h_d(k)$, $S(k)=\prod_{j\le k}(1-h_d(j)-h_r(j))$.
Repayment competes with default, so $1-S$ is **not** the default probability.
Censored loans leave the risk set; they are never counted as non-defaults.
"""
    )

    st.subheader("Cumulative incidence of charge-off by window")
    cif = bundle.table(S + "nonparametric_cif.csv")
    cif = cif[cif["interpretable"]].copy()
    cif["window_label"] = cif["window"].map(lambda w: WINDOW_LABEL.get(w, w))
    fig = px.line(
        cif,
        x="horizon_years",
        y="cif_default",
        color="window_label",
        markers=True,
        error_y=cif["cif_default_hi"] - cif["cif_default"],
        error_y_minus=cif["cif_default"] - cif["cif_default_lo"],
        labels={
            "horizon_years": "Years since first disbursement",
            "cif_default": "Cumulative incidence of charge-off",
            "window_label": "Approval window",
        },
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "**Measured**, nonparametric (Aalen–Johansen form). Population: the modelling "
        "sample (resolved loans). Horizons are shown only where calendar follow-up "
        "reaches them for at least 99.9% of loans; beyond that the resolved-only "
        "population is selected. 95% intervals: approval-month block bootstrap."
    )

    st.subheader("Competing-risks model versus observed, by horizon")
    mc = bundle.table(S + "model_cif_vs_observed.csv")
    st.dataframe(mc, hide_index=True, width="stretch")
    st.caption(
        f"Multinomial discrete-time model trained FY{summ['training_window'][0]}–"
        f"{summ['training_window'][1]} (same window as the champion); raw scores. "
        "Predicted repayment incidence is unreliable: see repayment-date quality below. "
        "The five-year cumulative PD is calibrated and compared with the champion on "
        "the Internal validation page."
    )

    with st.expander("Five-year cumulative PD: calibrated metrics"):
        st.json(summ["five_year_metrics_calibrated"])
    with st.expander("Label consistency check"):
        st.dataframe(bundle.table(S + "label_identity_check.csv"), hide_index=True)
        st.caption(
            "With no censoring before ten years, the five-year cumulative incidence "
            "equals the share charged off within five years: the label."
        )
    with st.expander(
        "Repayment-date quality (why repayment timing is not modelled with confidence)"
    ):
        st.dataframe(bundle.table(S + "pif_timing_quality.csv"), hide_index=True)
        st.caption(
            "Many paid-in-full dates fall on two 2005 batch dates and most on month "
            "ends: repayment timing before 2005 is not a loan-level event date."
        )
    with st.expander(
        "Sensitivity: withheld outcomes (EXEMPT) censored at the data date"
    ):
        st.dataframe(bundle.table(S + "exempt_sensitivity.csv"), hide_index=True)
        st.caption(
            "**Assumption**: EXEMPT loans (outcome withheld under FOIA) are event-free "
            "until the data date. Their true outcome is not in the data."
        )
