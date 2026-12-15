"""Nonparametric discrete-time competing-risks life table (Aalen-Johansen form).

For interval k with n_k loans at risk, d_k defaults and r_k repayments:
    h_d(k) = d_k / n_k,   h_r(k) = r_k / n_k,
    S(k)   = prod_{j<=k} (1 - h_d(j) - h_r(j))        (event-free probability)
    F_d(k) = sum_{j<=k} S(j-1) h_d(j)                  (cumulative incidence of default)
    F_r(k) = sum_{j<=k} S(j-1) h_r(j)
Censored loans leave the risk set after their last observed interval, so they are
never counted as non-defaults. 1 - S is NOT the default probability when repayment
competes: F_d is.

With no censoring before k, F_d(k) equals the share of loans that defaulted by k,
whatever the recorded repayment dates are (the repayment terms cancel). Tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sme_credit.survival.events import DEFAULT, NONE, REPAY


def life_table(hist: pd.DataFrame, max_years: int) -> pd.DataFrame:
    h = hist[hist["valid"]]
    t = h["time"].to_numpy()
    e = h["event"].to_numpy()
    size = max_years + 2
    last = np.bincount(t, minlength=size)  # loans whose last interval is k
    n = last[::-1].cumsum()[::-1]  # at risk in k: last interval >= k
    d = np.bincount(t[e == DEFAULT], minlength=size)
    r = np.bincount(t[e == REPAY], minlength=size)
    c = np.bincount(t[e == NONE], minlength=size)
    ks = np.arange(1, max_years + 1)
    n, d, r, c = n[ks], d[ks], r[ks], c[ks]
    # Hazards are undefined where nobody is at risk. Such an interval contributes
    # nothing to S or CIF (no loan can exit there), so the contribution is an explicit
    # zero here while the reported hazard stays NaN. This is not a missing-value fill.
    at_risk = n > 0
    with np.errstate(invalid="ignore", divide="ignore"):
        hd = np.where(at_risk, d / np.maximum(n, 1), np.nan)
        hr = np.where(at_risk, r / np.maximum(n, 1), np.nan)
    hd0 = np.where(at_risk, hd, 0.0)
    hr0 = np.where(at_risk, hr, 0.0)
    surv = np.cumprod(1 - hd0 - hr0)
    prev = np.r_[1.0, surv[:-1]]
    cif_d = np.cumsum(prev * hd0)
    cif_r = np.cumsum(prev * hr0)
    out = pd.DataFrame(
        {
            "k": ks,
            "at_risk": n,
            "defaults": d,
            "repayments": r,
            "censored": c,
            "hazard_default": hd,
            "hazard_repay": hr,
            "event_free": surv,
            "cif_default": cif_d,
            "cif_repay": cif_r,
        }
    )
    # Beyond the last interval with anyone at risk, nothing is estimable.
    out.loc[out["at_risk"] == 0, ["event_free", "cif_default", "cif_repay"]] = np.nan
    return out
