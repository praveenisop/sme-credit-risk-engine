"""Internal validation (not external): model-risk rating, uncertainty, calibration, segments."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from views.common import TEST_NOTE, WINDOW_LABEL, measured_badge

V = "reports/phase5/validation/"


def _missing(bundle, rel: str) -> bool:
    if bundle.has(rel):
        return False
    st.info(f"Not Available: `{rel}` is not in the app bundle.")
    return True


def render(bundle) -> None:
    st.title("Internal validation")
    measured_badge()
    st.info(TEST_NOTE)
    if _missing(bundle, V + "model_risk.json"):
        return
    mr = bundle.json(V + "model_risk.json")
    st.subheader(f"Model-risk rating: {mr['overall']}")
    st.dataframe(mr["dimensions"], hide_index=True, width="stretch")
    st.caption(
        "Rule-based rating of **Measured** evidence. The rules (`configs/hardening.toml`, "
        "`[model_risk]`) are a learning-project heuristic set after the Phase 3 results "
        "were known (**Assumption**), not a supervisory standard. Overall = worst "
        "dimension. No reviewer has signed off this model."
    )

    met = bundle.table(V + "metrics.csv")
    boot = bundle.table(V + "bootstrap_intervals.csv")
    st.subheader("Discrimination with block-bootstrap intervals")
    b = boot[
        (boot["scheme"] == "approval_month_blocks_refit_calibrator")
        & (boot["metric"] == "roc_auc")
    ].merge(
        met[met["score"] == "cal"][["model", "window", "roc_auc"]],
        on=["model", "window"],
    )
    b["window_label"] = b["window"].map(WINDOW_LABEL)
    fig = px.scatter(
        b,
        x="roc_auc",
        y="model",
        color="window_label",
        error_x=b["hi"] - b["roc_auc"],
        error_x_minus=b["roc_auc"] - b["lo"],
        labels={
            "roc_auc": "ROC-AUC (calibrated score)",
            "model": "",
            "window_label": "Window",
        },
    )
    fig.update_traces(marker={"size": 10})
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Population: SBA 7(a) modelling sample, out-of-time windows. 95% intervals from "
        "500 replicates resampling approval months within approval year. Intervals do "
        "not cover uncertainty about future economic regimes."
    )

    if bundle.has(V + "paired_differences.csv"):
        st.subheader("Challenger minus champion (paired, same resampled loans)")
        pdiff = bundle.table(V + "paired_differences.csv")
        st.dataframe(
            pdiff[["model", "window", "metric", "difference", "lo", "hi"]],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Lower log loss / Brier and higher ROC-AUC are better. An interval that "
            "excludes zero is a difference beyond resampling noise. No challenger is "
            "promoted automatically."
        )

    st.subheader("Calibration out of time")
    c = met[met["score"] == "cal"][
        [
            "model",
            "window",
            "observed_rate",
            "mean_pd",
            "oe_ratio",
            "citl",
            "calibration_slope",
        ]
    ]
    st.dataframe(c, hide_index=True, width="stretch")
    st.caption(
        "O/E = observed ÷ expected defaults. CITL = intercept of an offset logistic "
        "model (0 is perfect); slope 1 is perfect. Validation scores are "
        "leave-one-approval-year-out; test and stress use the validation calibrator."
    )
    rel = bundle.table(V + "reliability.csv")
    rel = rel[rel["model"] == bundle.champion_id].copy()
    rel["window_label"] = rel["window"].map(WINDOW_LABEL)
    fig2 = px.scatter(
        rel,
        x="mean_pd",
        y="observed",
        color="window_label",
        error_y=rel["observed_hi"] - rel["observed"],
        error_y_minus=rel["observed"] - rel["observed_lo"],
        labels={
            "mean_pd": "Mean predicted PD (decile)",
            "observed": "Observed default rate",
            "window_label": "Window",
        },
    )
    top = float(max(rel["mean_pd"].max(), rel["observed_hi"].max()))
    fig2.add_shape(type="line", x0=0, y0=0, x1=top, y1=top, line={"dash": "dot"})
    fig2.update_xaxes(tickformat=".0%")
    fig2.update_yaxes(tickformat=".0%")
    st.plotly_chart(fig2, width="stretch")
    st.caption(
        f"Champion `{bundle.champion_id}`, equal-count deciles of calibrated PD, 95% "
        "approval-month block-bootstrap intervals of the observed rate (clustering "
        "respected). Dotted line = perfect calibration."
    )

    with st.expander("Brier skill against feasible and infeasible benchmarks"):
        sk = bundle.table(V + "brier_skill.csv")
        st.dataframe(
            sk[sk["model"] == bundle.champion_id], hide_index=True, width="stretch"
        )
        st.caption(
            "Skill = 1 − Brier(model) / Brier(benchmark). The window's own observed rate "
            "is not a feasible forecast; it isolates ranking skill."
        )
    with st.expander("Segment calibration (small segments suppressed)"):
        seg = bundle.table(V + "segment_calibration.csv")
        st.dataframe(
            seg[seg["model"] == bundle.champion_id], hide_index=True, width="stretch"
        )
        st.caption(
            "Segments with fewer than 500 loans or 20 defaults show no outcome "
            "statistics (disclosure control and noise)."
        )
    with st.expander("Threshold performance (cut-offs fixed on validation)"):
        st.dataframe(
            bundle.table(V + "thresholds.csv"), hide_index=True, width="stretch"
        )
    if bundle.has("docs/validation_report.md"):
        with st.expander("Full validation report"):
            st.markdown((bundle.path / "docs/validation_report.md").read_text("utf-8"))
