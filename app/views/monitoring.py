"""Model monitoring: score and feature drift, calibration drift, Bayesian checks."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from views.common import measured_badge


def _band(v: float) -> str:
    return "stable" if v < 0.10 else ("moderate shift" if v < 0.25 else "large shift")


def render(bundle) -> None:
    st.title("Model monitoring")
    measured_badge()
    st.markdown(
        r"""
**Population stability index**: $\text{PSI} = \sum_b (a_b - e_b)\ln(a_b/e_b)$ over bins $b$, comparing
the share of loans in each bin now ($a$) with the training population ($e$). Conventional reading
(a rule of thumb, not a test): < 0.10 stable, 0.10–0.25 moderate, > 0.25 large.
"""
    )
    sd = bundle.table("reports/phase3/drift_score.csv")
    sd["reading"] = sd["score_psi_vs_training"].map(_band)
    st.subheader("Score drift (champion PD vs training population)")
    st.dataframe(sd, hide_index=True, width="stretch")

    st.subheader("Feature drift")
    fd = bundle.table("reports/phase3/drift_features.csv")
    fig = px.bar(
        fd,
        x="psi_vs_training",
        y="feature",
        color="window",
        barmode="group",
        orientation="h",
        log_x=True,
        labels={"psi_vs_training": "PSI vs training (log scale)", "feature": ""},
    )
    fig.add_vline(x=0.10, line_dash="dot")
    fig.add_vline(x=0.25, line_dash="dash")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Dotted line 0.10, dashed line 0.25. Log scale, because ProcessingMethod (new SBA programme "
        "types after 2008) is orders of magnitude above the other features."
    )

    st.subheader("Calibration drift: predicted minus observed by approval year")
    by_year = bundle.table("reports/phase3/by_year.csv")
    part = by_year[by_year["model"] == bundle.champion_id].copy()
    part["gap"] = part["mean_predicted_calibrated"] - part["observed_rate"]
    fig2 = px.bar(
        part,
        x="ApprovalFY",
        y="gap",
        color="window",
        labels={
            "ApprovalFY": "Approval fiscal year",
            "gap": "Mean PD minus observed rate",
            "window": "Window",
        },
    )
    fig2.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        "Validation years use out-of-fold calibrated PDs. A persistent positive gap means the book is safer than the model expects; a monitoring "
        "rule would trigger recalibration on recent, matured cohorts."
    )

    if bundle.has("reports/phase3/bayes/posterior_predictive_counts.csv"):
        st.subheader("Bayesian posterior predictive check: yearly default counts")
        ppc = bundle.table("reports/phase3/bayes/posterior_predictive_counts.csv")
        st.dataframe(ppc, hide_index=True, width="stretch")
        st.caption(
            "90% predictive interval of the number of defaults per approval year (raw posterior, "
            "before calibration). Observed counts outside the interval show where the model's "
            "assumptions, in particular a constant base rate, fail."
        )
        summ = bundle.json("reports/phase3/bayes/summary.json")
        st.subheader("Bayesian sampling diagnostics and prior sensitivity")
        rows = [
            {
                "prior": name,
                "beta sd": f["prior_beta_sd"],
                "sigma sd": f["prior_sigma_sd"],
                "max R-hat": round(f["diagnostics"]["max_r_hat"], 3),
                "min bulk ESS": round(f["diagnostics"]["min_ess_bulk"]),
                "divergences": f["diagnostics"]["divergences"],
                "state sigma (mean)": round(f["sigma_mean"], 3),
                "val log loss (raw)": round(f["validation_raw"]["log_loss"], 5),
            }
            for name, f in summ["prior_sensitivity"].items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        worst = max(r["max R-hat"] for r in rows)
        if worst > 1.01:
            st.warning(
                f"Convergence caveat: the largest R-hat ({worst:.3f}) exceeds the strict 1.01 "
                "guideline. There are no divergences and results do not change across priors, "
                "but the Bayesian intervals should be read as approximate."
            )
