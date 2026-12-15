"""Executive dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import (
    TEST_NOTE,
    ci,
    limitations_box,
    measured_badge,
    model_label,
    num,
    pct,
    readable,
    results,
)


def render(bundle) -> None:
    res = results(bundle)
    champ_id = res["champion"]
    champ = res["models"][champ_id]
    val, test = champ["windows"]["validation"], champ["windows"]["test"]
    v, t = val["calibrated"], test["calibrated"]

    st.title("SME Credit Risk Intelligence Engine")
    st.markdown(
        "A learning and portfolio project: probability-of-default (PD) modelling, calibration, "
        "explainability and expected-loss decision support, built on the public **US SBA 7(a)** "
        "loan file (1.2 million loans approved FY1991–2016; target: charged off within five "
        "years of disbursement)."
    )
    measured_badge()
    limitations_box()

    st.subheader(
        f"Champion: {model_label(champ_id)}, {champ['calibration']} calibration"
    )
    c = st.columns(4)
    c[0].metric(
        "Validation ROC-AUC (out-of-fold)",
        num(v["roc_auc"]),
        help=(
            f"95% CI {ci(val, 'roc_auc')}. Out-of-fold: each validation year is scored by a "
            "calibrator fitted on the other validation years, which lowers pooled ROC-AUC. "
            f"Raw model ROC-AUC on validation: {num(val['raw']['roc_auc'])}."
        ),
    )
    c[1].metric(
        "Validation log loss (out-of-fold)",
        num(v["log_loss"], 4),
        help=f"95% CI {ci(val, 'log_loss', 4)}. The model-selection criterion.",
    )
    c[2].metric("Validation Brier score", num(v["brier"], 4))
    c[3].metric(
        "Validation mean PD vs observed",
        f"{pct(v['mean_predicted'])} vs {pct(v['default_rate'])}",
    )
    c = st.columns(4)
    c[0].metric(
        "Test ROC-AUC (exploratory)",
        num(t["roc_auc"]),
        help=f"95% CI {ci(test, 'roc_auc')}",
    )
    c[1].metric("Test log loss (exploratory)", num(t["log_loss"], 4))
    c[2].metric("Test Brier score (exploratory)", num(t["brier"], 4))
    c[3].metric(
        "Test mean PD vs observed (exploratory)",
        f"{pct(t['mean_predicted'])} vs {pct(t['default_rate'])}",
    )
    st.info(TEST_NOTE)

    st.subheader("Observed and predicted default rate by approval year")
    by_year = bundle.table("reports/phase3/by_year.csv")
    cy = by_year[by_year["model"] == champ_id]
    long = readable(
        cy.melt(
            id_vars=["ApprovalFY", "window"],
            value_vars=[
                "observed_rate",
                "mean_predicted_calibrated",
                "mean_predicted_raw",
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
            "rate": "Five-year default rate",
            "ApprovalFY": "Approval fiscal year",
            "series": "",
        },
    )
    fig.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Validation years (FY2009–11) show out-of-fold calibrated PD. The raw model carries the "
        "higher default level of its FY1991–2008 training data; the calibrator corrects the level."
    )

    later = cy[cy["window"].isin(["test", "stress"])]["observed_rate"]
    drift = bundle.table("reports/phase3/drift_features.csv")
    pm = drift[drift["feature"] == "ProcessingMethod"]["psi_vs_training"]
    st.subheader("What the investigation established")
    st.markdown(
        f"""
- **Outcome leakage removed.** `TermInMonths` encodes the outcome: 91% of defaulted loans have a
  term that is not a whole number of years, against 15–23% of others, and alone it scores ROC-AUC
  0.927. It is excluded, and a leakage screen now stops any run where one feature exceeds 0.80.
- **Era-coded fields removed.** `CollateralInd` reverses its association with default between eras,
  and `BusinessAge` changes its category coding. Both are excluded.
- **Base-rate shift.** Default rates were 22–28% for FY2006–08 approvals and
  {pct(later.min())}–{pct(later.max())} for FY2012–16. Validation-fitted calibration corrects the
  level for FY2009–11, but the rate kept falling, so the champion over-predicts on the test window
  ({pct(t["mean_predicted"])} against {pct(t["default_rate"])} observed).
- **Modest ranking power.** Raw ROC-AUC is {num(val["raw"]["roc_auc"])} on validation and
  {num(t["roc_auc"])} on the exploratory test window. Inputs are limited to loan attributes known
  at approval: no financial statements, credit bureau or transaction data.
- **Programme-mix drift.** `ProcessingMethod` is the most useful input (removing it costs most in the
  ablation) and also the most drifted (PSI {num(pm.min(), 1)}–{num(pm.max(), 1)}), because new SBA
  programme types appear after 2008.
"""
    )

    st.subheader("A five-minute walkthrough")
    st.markdown(
        """
1. **Model comparison**: four finalists and a Bayesian challenger, with bootstrap intervals.
2. **Calibration**: reliability curves, and why the level drifts by approval year.
3. **Explainability**: TreeSHAP importance, the feature ablation and the leakage screen.
4. **PD prediction**: enter a *synthetic* borrower and see the PD, its explanation and a Bayesian
   credible interval.
5. **Expected-loss calculator**: turn that PD into expected loss, expected profit and a break-even
   PD under assumptions you control.
6. **Portfolio & cohorts / Model monitoring**: back-tests, scenarios, segment results and drift.
7. **Documentation & limitations**: the model card and the responsible-use statement.
"""
    )
