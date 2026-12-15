"""Survival framework: interval arithmetic, censoring, life table and hazard model."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sme_credit.baseline.features import FeatureSchema
from sme_credit.survival.events import (
    DEFAULT,
    NONE,
    REPAY,
    event_history,
    interval_of,
    observed_intervals,
    person_period,
)
from sme_credit.survival.lifetable import life_table
from sme_credit.survival.model import HazardModel, cif_from_hazards

T = pd.Timestamp


def _loans(rows):
    cols = [
        "FirstDisbursementDate",
        "LoanStatus",
        "ChargeOffDate",
        "PaidInFullDate",
        "AsOfDate",
    ]
    df = pd.DataFrame(rows, columns=cols)
    for c in cols:
        if c != "LoanStatus":
            df[c] = pd.to_datetime(df[c])
    return df


def test_interval_boundaries_match_the_five_year_label():
    start = pd.Series([T("2000-02-29")] * 5)
    # The label counts charge-off <= start + DateOffset(years=5) as a default.
    edge = start + pd.DateOffset(years=5)
    when = pd.Series(
        [
            T("2000-02-29"),
            edge[0],
            edge[0] + pd.Timedelta(days=1),
            T("2001-02-28"),
            T("1999-12-31"),
        ]
    )
    k = interval_of(start, when, max_years=10)
    assert k[0] == 1  # event on the start date falls in interval 1
    assert k[1] == 5  # exactly on the five-year boundary: inside the horizon
    assert k[2] == 6
    assert k[3] == 1  # leap-day start: 2000-02-29 + 1 year = 2001-02-28
    assert np.isnan(k[4])  # before the start: timing unknown


def test_interval_later_than_max_and_missing():
    start = pd.Series([T("2000-01-01"), T("2000-01-01")])
    when = pd.Series([T("2015-01-01"), pd.NaT])
    k = interval_of(start, when, max_years=10)
    assert k[0] == 11
    assert np.isnan(k[1])


def test_observed_intervals_counts_complete_years_only():
    start = pd.Series([T("2020-06-01"), T("2010-01-01")])
    asof = pd.Series([T("2023-05-31"), T("2026-09-30")])
    assert observed_intervals(start, asof, 10).tolist() == [2, 10]


def test_event_history_codes_and_censoring():
    df = _loans(
        [
            ("2000-01-01", "CHGOFF", "2002-06-01", None, "2026-09-30"),  # default in 3
            ("2000-01-01", "PIF", None, "2000-12-31", "2026-09-30"),  # repay in 1
            (
                "2000-01-01",
                "PIF",
                None,
                "2014-01-01",
                "2026-09-30",
            ),  # after 10: censored
            ("2020-06-01", "EXEMPT", None, None, "2023-07-01"),  # censored at 3
            ("2000-01-01", "PIF", None, "1999-01-01", "2026-09-30"),  # PIF before start
            (None, "CHGOFF", "2002-01-01", None, "2026-09-30"),  # no start date
        ]
    )
    h = event_history(df, max_years=10)
    assert h["time"].tolist()[:4] == [3, 1, 10, 3]
    assert h["event"].tolist()[:4] == [DEFAULT, REPAY, NONE, NONE]
    assert h["valid"].tolist() == [True, True, True, True, False, False]


def test_person_period_rows_and_outcomes():
    hist = pd.DataFrame(
        {
            "time": [3, 1, 2, 0, 4],
            "event": [DEFAULT, REPAY, NONE, NONE, REPAY],
            "valid": [True, True, True, True, False],
        }
    )
    pp = person_period(hist)
    assert len(pp) == 3 + 1 + 2  # zero-time and invalid loans contribute nothing
    assert pp.loc[pp["loan"] == 0, "k"].tolist() == [1, 2, 3]
    assert pp.loc[pp["loan"] == 0, "outcome"].tolist() == [0, 0, DEFAULT]
    assert pp.loc[pp["loan"] == 1, "outcome"].tolist() == [REPAY]
    assert pp.loc[pp["loan"] == 2, "outcome"].tolist() == [0, 0]  # censored: never 1


def test_cif_equals_share_defaulted_without_censoring():
    rng = np.random.default_rng(0)
    n = 5000
    time = rng.integers(1, 11, n)
    event = rng.choice([DEFAULT, REPAY], n, p=[0.2, 0.8])
    hist = pd.DataFrame({"time": time, "event": event, "valid": True})
    lt = life_table(hist, 10).set_index("k")
    for h in (1, 3, 5, 10):
        share = np.mean((event == DEFAULT) & (time <= h))
        assert lt.at[h, "cif_default"] == pytest.approx(share, abs=1e-12)
    assert lt.at[10, "cif_default"] + lt.at[10, "cif_repay"] == pytest.approx(1.0)


def test_censored_loans_are_not_counted_as_non_defaults():
    # Two loans default in year 2; two are censored after year 1 (still at risk in
    # year 1 only). Naive share: 2/4 = 0.5. Life table: h1 = 0, h2 = 2/2 -> F(2) = 1.
    hist = pd.DataFrame(
        {"time": [2, 2, 1, 1], "event": [DEFAULT, DEFAULT, NONE, NONE], "valid": True}
    )
    lt = life_table(hist, 3).set_index("k")
    assert lt.at[2, "at_risk"] == 2
    assert lt.at[2, "cif_default"] == pytest.approx(1.0)
    assert np.isnan(lt.at[3, "cif_default"])  # nobody at risk: not estimable


def test_cif_from_hazards_bounds():
    hd = np.full((2, 5), 0.1)
    hr = np.full((2, 5), 0.2)
    fd, fr = cif_from_hazards(hd, hr)
    assert np.all(np.diff(fd, axis=1) > 0)
    assert np.all(fd + fr <= 1.0)
    assert fd[0, 0] == pytest.approx(0.1)
    assert fd[0, 1] == pytest.approx(0.1 + 0.7 * 0.1)


def _synthetic_loans(n, seed):
    rng = np.random.default_rng(seed)
    risky = rng.integers(0, 2, n)
    loans = pd.DataFrame(
        {
            "GrossApproval": rng.lognormal(11, 1, n),
            "Sector": np.where(risky == 1, "A", "B"),
        }
    )
    hd = np.where(risky == 1, 0.08, 0.02)
    time = np.zeros(n, dtype=int)
    event = np.zeros(n, dtype=int)
    for i in range(n):
        for k in range(1, 6):
            u = rng.random()
            if u < hd[i]:
                time[i], event[i] = k, DEFAULT
                break
            if u < hd[i] + 0.15:
                time[i], event[i] = k, REPAY
                break
        else:
            time[i] = 5
    hist = pd.DataFrame({"time": time, "event": event, "valid": True})
    return loans, hist


def test_hazard_model_recovers_ordering_and_handles_unseen_levels():
    schema = FeatureSchema(
        numeric=("GrossApproval",),
        log_numeric=("GrossApproval",),
        categorical=("Sector",),
    )
    loans, hist = _synthetic_loans(4000, seed=1)
    model = HazardModel(schema, max_years=5, alpha=1e-4).fit(loans, person_period(hist))
    assert model.converged
    new = pd.DataFrame({"GrossApproval": [1e5, 1e5, 1e5], "Sector": ["A", "B", "Z"]})
    fd, fr = model.cumulative_incidence(new)
    assert fd.shape == (3, 5)
    assert fd[0, 4] > fd[1, 4]  # risky sector has higher cumulative PD
    assert np.all(fd + fr <= 1.0 + 1e-12)
    assert np.isfinite(fd[2]).all()  # unseen level scored at the reference level
    assert model.predict_proba(new).tolist() == fd[:, 4].tolist()
    with pytest.raises(ValueError):
        model.predict_proba(new, horizon=6)
    # Mean predicted five-year CIF close to the nonparametric estimate in-sample.
    lt = life_table(hist, 5).set_index("k")
    assert model.predict_proba(loans).mean() == pytest.approx(
        lt.at[5, "cif_default"], abs=0.01
    )
