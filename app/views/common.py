"""Shared helpers for the app pages: labels, formatting and the evidence legend."""

from __future__ import annotations

import pandas as pd
import streamlit as st

WINDOW_LABEL = {
    "validation": "Validation FY2009–11 (decides)",
    "test": "Test FY2012–14 (exploratory)",
    "stress": "Stress FY2015–16 (informational)",
}
TEST_NOTE = (
    "The FY2012–14 test outcomes were inspected during an earlier diagnosis, so test "
    "results are **exploratory**, not an untouched holdout. Every model, calibration "
    "and threshold choice was made on validation."
)

# Readable names for column names that appear in chart legends.
SERIES_LABEL = {
    "observed_rate": "Observed default rate",
    "observed_default_rate": "Observed default rate",
    "mean_predicted": "Mean PD (calibrated)",
    "mean_predicted_calibrated": "Mean PD (calibrated)",
    "mean_predicted_raw": "Mean PD (raw model)",
    "expected_loss_rate_gross": "Expected loss rate (gross)",
    "expected_loss_rate_lender": "Expected loss rate (lender view)",
    "realised_loss_rate_proxy": "Realised charge-off rate (proxy)",
}

EVIDENCE_LEGEND = (
    "**Measured**: produced by a pipeline run on the SBA data. "
    "**Assumption**: a stated input you can change (economics, CCF, scenarios). "
    "**Illustrative**: a synthetic example (the borrower you enter). "
    "**Simulated**: assumptions applied to observed outcomes."
)

LIMITATIONS = (
    "US SBA 7(a) public data only: **not** validated for any lender's portfolio, including "
    "UK or German SME lending. Charge-off dates are an observed proxy for default timing. "
    "LGD is a charge-off severity proxy, not economic LGD. Ranking power out of time is "
    "modest and the base rate keeps moving. **Not IFRS 9.** Not for decisions on real "
    "applicants."
)


def pct(x, digits=1) -> str:
    return "–" if x is None else f"{100 * x:.{digits}f}%"


def num(x, digits=3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def ci(window: dict, key: str, digits=3) -> str:
    c = (window.get("calibrated_ci95") or {}).get(key)
    return "" if not c else f"[{c['lo']:.{digits}f}, {c['hi']:.{digits}f}]"


def results(bundle) -> dict:
    return bundle.json("reports/phase3/results.json")


def model_label(mid: str) -> str:
    family, _, window = mid.partition("_")
    fam = {"logistic": "Logistic (L2)", "lightgbm": "LightGBM"}.get(family, family)
    win = {"primary": "FY1991–2003", "full": "FY1991–2008"}.get(window, window)
    return f"{fam} · {win}"


def readable(long: pd.DataFrame, column: str = "series") -> pd.DataFrame:
    """Replace column-name values in a melted frame with readable legend labels."""
    out = long.copy()
    out[column] = out[column].map(lambda s: SERIES_LABEL.get(s, s))
    return out


def measured_badge() -> None:
    st.caption(
        "Figures on this page are **Measured** from pipeline runs unless labelled "
        "otherwise. Labels: " + EVIDENCE_LEGEND
    )


def limitations_box() -> None:
    st.warning("**Limitations.** " + LIMITATIONS)


def sidebar_notice() -> None:
    st.sidebar.markdown("**Evidence labels**")
    st.sidebar.caption(EVIDENCE_LEGEND)
    st.sidebar.markdown("**Scope**")
    st.sidebar.caption(LIMITATIONS)
