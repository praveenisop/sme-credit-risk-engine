"""Bayesian reliability: sampler diagnostics, prior sensitivity, predictive checks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from views.common import measured_badge

B = "reports/phase5/bayes_v2/"


def render(bundle) -> None:
    st.title("Bayesian diagnostics (v2)")
    measured_badge()
    if not bundle.has(B + "summary.json"):
        st.info("Not Available: the Bayes v2 study is not in the app bundle.")
        return
    s = bundle.json(B + "summary.json")
    st.markdown(
        "The hierarchical logistic model of Phase 3 (v1) did not meet R-hat < 1.01. "
        "v2 is the **same model** sampled longer with a higher target acceptance "
        "rate, so any change in diagnostics is due to sampling. "
        f"Promotion: **{s.get('promotion', 'Not Available')}**."
    )
    rows = []
    for name, info in s["prior_sensitivity"].items():
        d, smp, v = (
            info.get("diagnostics", {}),
            info.get("sampler", {}),
            info.get("verdict", {}),
        )
        rows.append(
            {
                "prior": name,
                "max R-hat": d.get("max_r_hat"),
                "min bulk ESS": d.get("min_ess_bulk"),
                "min tail ESS": d.get("min_ess_tail"),
                "divergences": smp.get("divergences"),
                "min BFMI": smp.get("bfmi_min"),
                "tree-depth hits": smp.get("max_treedepth_hits"),
                "converged (all rules)": v.get("converged"),
            }
        )
    st.subheader("Convergence by prior")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Rule: R-hat < 1.01, bulk and tail ESS ≥ 400, no divergences, BFMI ≥ 0.3. "
        "A fit that misses any rule is reported as not converged; nothing is tuned "
        "to pass it."
    )

    if bundle.has(B + "posterior_predictive_by_group.csv"):
        st.subheader("Posterior predictive check by group")
        ppc = bundle.table(B + "posterior_predictive_by_group.csv")
        share = (
            ppc.groupby([c for c in ("window", "group") if c in ppc.columns])[
                "observed_inside_90"
            ]
            .mean()
            .reset_index(name="share inside 90% interval")
        )
        st.dataframe(share, hide_index=True, width="stretch")
        with st.expander("All groups"):
            st.dataframe(ppc, hide_index=True, width="stretch")
        st.caption(
            "Observed default counts against the 90% posterior predictive interval "
            "(raw posterior, before calibration). Groups under 500 loans are not shown. "
            "About 90% inside is expected if the model fits; far fewer out of time "
            "shows the level shift the model cannot know about."
        )

    if bundle.has(B + "interval_widths.csv"):
        st.subheader("Individual uncertainty: seen versus unseen states")
        iw = bundle.table(B + "interval_widths.csv")
        fig = px.bar(
            iw,
            x="size_band",
            y="width_median",
            color="state_seen_in_training",
            barmode="group",
            labels={
                "size_band": "Loan size band",
                "width_median": "Median 90% credible-interval width of PD",
                "state_seen_in_training": "Borrower state in training",
            },
        )
        fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(fig, width="stretch")
        st.caption(
            "Partial pooling: a state absent from training gets the population-level "
            "effect with its full between-state uncertainty, so its intervals are wider."
        )
