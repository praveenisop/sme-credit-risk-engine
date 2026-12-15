"""Event histories in calendar loan years.

Definitions (also in docs/survival_analysis.md):
- Time origin: FirstDisbursementDate (the same origin as the five-year label).
- Interval k (k = 1, 2, ...): (start + (k-1) years, start + k years], with the same
  calendar arithmetic as the label (pandas DateOffset). An event on the start date
  falls in interval 1. So "default in intervals 1..5" equals the five-year label.
- Events: default = ChargeOffDate (observed proxy for the default date);
  repayment = PaidInFullDate (recorded date; a proxy with known batch effects).
- Censoring: a loan with no event is observed through interval k when
  start + k years <= AsOfDate. Administrative censoring after ``max_years``.

Event codes: 0 = no event (censored), 1 = default, 2 = repayment.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NONE, DEFAULT, REPAY = 0, 1, 2


def interval_of(start: pd.Series, when: pd.Series, max_years: int) -> np.ndarray:
    """First k in 1..max_years with when <= start + k years; max_years + 1 if later.

    NaN where either date is missing or when < start.
    """
    out = np.full(len(start), max_years + 1, dtype=float)
    assigned = np.zeros(len(start), dtype=bool)
    for k in range(1, max_years + 1):
        boundary = start + pd.DateOffset(years=k)
        hit = (when <= boundary).to_numpy() & ~assigned
        out[hit] = k
        assigned |= hit
    bad = (when.isna() | start.isna() | (when < start)).to_numpy()
    out[bad] = np.nan
    return out


def observed_intervals(start: pd.Series, asof: pd.Series, max_years: int) -> np.ndarray:
    """Number of complete intervals observed before the data date (0..max_years)."""
    out = np.zeros(len(start), dtype=int)
    for k in range(1, max_years + 1):
        out[((start + pd.DateOffset(years=k)) <= asof).to_numpy()] = k
    return out


def event_history(df: pd.DataFrame, max_years: int) -> pd.DataFrame:
    """Per loan: last interval at risk (``time``), event code and a validity flag.

    - CHGOFF: event 1 in its interval (if within max_years), else censored at max.
    - PIF: event 2 in its interval, likewise. PIF date missing or before the start
      date: timing unknown -> ``valid`` False (excluded from timing analyses and
      counted, never imputed).
    - Any other status (EXEMPT = active, outcome withheld): censored at the number
      of complete intervals observed before AsOfDate.
    """
    start = df["FirstDisbursementDate"]
    status = df["LoanStatus"].astype(str).to_numpy()
    k_chg = interval_of(start, df["ChargeOffDate"], max_years)
    k_pif = interval_of(start, df["PaidInFullDate"], max_years)
    k_obs = observed_intervals(start, df["AsOfDate"], max_years)

    time = k_obs.astype(float)
    event = np.full(len(df), NONE, dtype=int)
    valid = start.notna().to_numpy().copy()

    chg = status == "CHGOFF"
    pif = status == "PIF"
    for mask, k, code in ((chg, k_chg, DEFAULT), (pif, k_pif, REPAY)):
        known = mask & ~np.isnan(k)
        within = known & (k <= max_years)
        time[within] = k[within]
        event[within] = code
        later = known & (k > max_years)
        time[later] = max_years
        valid &= ~(mask & np.isnan(k))
    return pd.DataFrame(
        {"time": time.astype(int), "event": event, "valid": valid}, index=df.index
    )


def person_period(hist: pd.DataFrame) -> pd.DataFrame:
    """Expand to one row per loan-interval at risk: loan (position), k, outcome.

    Loan i with last interval T_i contributes rows k = 1..T_i; the outcome is 0 on
    every row except the last, which carries the loan's event code (0 if censored).
    """
    keep = hist["valid"].to_numpy() & (hist["time"].to_numpy() > 0)
    reps = hist["time"].to_numpy()[keep]
    loan = np.repeat(np.flatnonzero(keep), reps)
    first_row = np.repeat(np.cumsum(reps) - reps, reps)
    k = np.arange(len(loan)) - first_row + 1
    outcome = np.zeros(len(loan), dtype=int)
    outcome[np.cumsum(reps) - 1] = hist["event"].to_numpy()[keep]
    return pd.DataFrame({"loan": loan, "k": k, "outcome": outcome})
