"""Alerts and governance: cohort monitoring states, thresholds, versions, change log."""

from __future__ import annotations

import streamlit as st

from views.common import measured_badge

M = "reports/phase5/monitoring/"
ICON = {
    "GREEN": "🟢 GREEN",
    "AMBER": "🟠 AMBER",
    "RED": "🔴 RED",
    "NOT ASSESSED": "⚪ NOT ASSESSED",
}


def render(bundle) -> None:
    st.title("Alerts & governance")
    measured_badge()
    if not bundle.has(M + "summary.json"):
        st.info("Not Available: monitoring outputs are not in the app bundle.")
        return
    summ = bundle.json(M + "summary.json")
    st.warning(
        "**Historical replay.** Every cohort's five-year outcome is already known here. "
        "A live monitor sees the leading indicators (PSI) at approval and the lagging "
        "ones (O/E, ROC-AUC) only five years later."
    )

    st.subheader("Model deterioration alerts by approval cohort (champion)")
    st.caption(
        "The overall state uses predictive evidence only: score PSI, predictive feature "
        "PSI, O/E and ROC-AUC drop. A structural data change does not set it."
    )
    co = bundle.table(M + "cohort_monitoring.csv")
    for c in (
        "score_psi_state",
        "feature_psi_state",
        "oe_state",
        "auc_state",
        "overall_state",
    ):
        co[c] = co[c].map(lambda s: ICON.get(s, s))
    st.dataframe(
        co[
            [
                "window",
                "ApprovalFY",
                "loans",
                "score_psi",
                "score_psi_state",
                "max_feature_psi",
                "max_psi_feature",
                "feature_psi_state",
                "oe_ratio",
                "oe_state",
                "auc_drop",
                "auc_state",
                "overall_state",
                "action",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Reference ROC-AUC (validation): {summ['auc_reference_validation']:.3f}. "
        "States come from fixed thresholds below; each state carries a recommended action."
    )

    st.subheader("Structural data-change alerts (reported separately)")
    st.warning(
        "A structural alert means the category mix of a configured feature changed. It "
        "is **not** evidence that the model deteriorated. Features: "
        f"{', '.join(summ.get('structural_features', [])) or 'none configured'}. "
        "Expect these alerts when programme codes appear or disappear in the data."
    )
    st.dataframe(
        co[
            [
                "window",
                "ApprovalFY",
                "structural_feature",
                "structural_mix_change",
                "structural_unseen_share",
                "structural_state",
                "structural_action",
            ]
        ],
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Structural PSI and the share of loans in categories unseen in training are "
        "reported whether or not they trigger an alert. Thresholds: `configs/hardening.toml`."
    )

    st.subheader("Thresholds and rationale")
    st.dataframe(bundle.table(M + "thresholds.csv"), hide_index=True, width="stretch")
    st.caption("Thresholds are stated **Assumptions** in `configs/hardening.toml`.")

    with st.expander("Segment calibration alerts"):
        seg = bundle.table(M + "segment_alerts.csv")
        seg["oe_state"] = seg["oe_state"].map(lambda s: ICON.get(s, s))
        st.dataframe(seg, hide_index=True, width="stretch")
    with st.expander("Model and data versions"):
        st.json(bundle.json(M + "versions.json"))
    for title, rel in (
        ("Model change log", "docs/model_change_log.md"),
        (
            "Validation sign-off template (unsigned)",
            "docs/validation_signoff_template.md",
        ),
    ):
        if bundle.has(rel):
            with st.expander(title):
                st.markdown((bundle.path / rel).read_text("utf-8"))
