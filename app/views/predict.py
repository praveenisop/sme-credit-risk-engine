"""PD prediction for a synthetic, illustrative borrower."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from sme_credit.app_support import (
    ILLUSTRATIVE,
    bayes_interval,
    borrower_frame,
    explain_one,
    option_lists,
)
from views.common import limitations_box, model_label, pct

DEFAULTS = {
    "BorrState": "CA",
    "ProjectState": "CA",
    "BusinessType": "CORPORATION",
    "RevolverStatus": "N",
    "FranchiseStatus": "unknown",
}


def _select(label, options, default):
    idx = options.index(default) if default in options else 0
    return st.selectbox(label, options, index=idx)


def render(bundle) -> None:
    st.title("PD prediction for a synthetic borrower")
    st.warning(
        "**Illustrative.** "
        + ILLUSTRATIVE
        + " The default values below are made up. Inputs are chosen by you; no SBA loan "
        "is looked up or shown. The dropdowns list only levels the model saw in training."
    )
    limitations_box()
    payload, meta = bundle.champion
    model = payload["model"]
    opts = option_lists(model)

    with st.form("borrower"):
        c1, c2 = st.columns(2)
        with c1:
            gross = st.number_input(
                "Approved amount (USD)",
                min_value=1_000.0,
                max_value=5_000_000.0,
                value=150_000.0,
                step=5_000.0,
            )
            share = st.slider("SBA guaranteed share", 0.0, 0.9, 0.75, 0.05)
            pm_opts = opts["ProcessingMethod"]
            processing = st.selectbox("Processing method", pm_opts, index=0)
            revolver = _select(
                "Revolving line of credit (Y/N)",
                opts["RevolverStatus"],
                DEFAULTS["RevolverStatus"],
            )
        with c2:
            state = _select("Borrower state", opts["BorrState"], DEFAULTS["BorrState"])
            pstate = _select(
                "Project state", opts["ProjectState"], DEFAULTS["ProjectState"]
            )
            btype = _select(
                "Business type", opts["BusinessType"], DEFAULTS["BusinessType"]
            )
            franchise = _select(
                "Franchise code recorded",
                opts["FranchiseStatus"],
                DEFAULTS["FranchiseStatus"],
            )
        submitted = st.form_submit_button("Estimate PD", type="primary")

    inputs = {
        "GrossApproval": gross,
        "SBAGuaranteedApproval": gross * share,
        "ProcessingMethod": processing,
        "RevolverStatus": revolver,
        "BorrState": state,
        "ProjectState": pstate,
        "BusinessType": btype,
        "FranchiseStatus": franchise,
    }
    if not submitted and "last_pd" not in st.session_state:
        st.info("Set the inputs and press **Estimate PD**.")
        return
    try:
        out = explain_one(payload, borrower_frame(inputs, model))
    except ValueError as exc:
        st.error(f"Invalid input: {exc}")
        return
    st.session_state["last_pd"] = {
        "pd": out["pd_calibrated"],
        "gross": gross,
        "share": share,
    }

    c = st.columns(3)
    c[0].metric("Calibrated 5-year PD", pct(out["pd_calibrated"], 2))
    c[1].metric(
        "Raw model PD",
        pct(out["pd_raw"], 2),
        help="Before the validation-fitted calibration",
    )
    if bundle.bayes is not None:
        b = bayes_interval(bundle.bayes[0], inputs)
        c[2].metric(
            "Bayesian 90% credible interval",
            f"{pct(b['lo'], 1)} – {pct(b['hi'], 1)}",
            help="Posterior uncertainty of the hierarchical challenger (banded inputs, state "
            "partially pooled), after its own validation calibration.",
        )
    st.caption(
        "The PD is a model output (**Measured** model, **Illustrative** input). "
        f"Model: {model_label(bundle.champion_id)} · artifact SHA-256 {meta['artifact_sha256'][:12]}…"
    )

    contrib = out["contributions"]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=["base"] + list(contrib.index) + ["raw log-odds"],
            x=[out["base_log_odds"]] + list(contrib.values) + [0],
            measure=["absolute"] + ["relative"] * len(contrib) + ["total"],
        )
    )
    fig.update_layout(
        title="Contributions to the raw log-odds (TreeSHAP / linear terms)", height=420
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "Positive bars raise the default risk; negative bars lower it. The calibrated PD then maps "
        "the raw log-odds through the validation-fitted calibrator. Use the expected-loss calculator "
        "to turn this PD into an expected loss and a lending decision."
    )
