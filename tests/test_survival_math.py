"""Known-answer tests for the survival mathematics (synthetic data, closed forms).

These check statistical correctness, not only that code runs: each estimator is
compared with a quantity whose value is known in closed form.
"""

import numpy as np
import pandas as pd
import pytest

from sme_credit.survival.events import DEFAULT, NONE, REPAY
from sme_credit.survival.lifetable import life_table
from sme_credit.survival.model import cif_from_hazards


def _simulate(n, hd, hr, years, seed, censor_at=None):
    """Loans with constant cause-specific hazards; optional fixed administrative
    censoring time per loan (observed through interval C with no event)."""
    rng = np.random.default_rng(seed)
    time = np.full(n, years)
    event = np.full(n, NONE)
    alive = np.ones(n, dtype=bool)
    for k in range(1, years + 1):
        u = rng.random(n)
        d_now = alive & (u < hd)
        r_now = alive & (u >= hd) & (u < hd + hr)
        time[d_now] = k
        event[d_now] = DEFAULT
        time[r_now] = k
        event[r_now] = REPAY
        alive &= ~(d_now | r_now)
    if censor_at is not None:
        c = censor_at
        cens = c < time
        # Censored before the event: observed through interval c, no event.
        time = np.where(cens, c, time)
        event = np.where(cens, NONE, event)
    return pd.DataFrame({"time": time, "event": event, "valid": True})


def closed_form_cif_default(hd, hr, H):
    """Competing risks, constant hazards: F_d(H) = hd/(hd+hr) * (1 - (1-hd-hr)^H)."""
    return hd / (hd + hr) * (1 - (1 - hd - hr) ** H)


def test_competing_risk_cif_matches_closed_form():
    hd, hr = 0.05, 0.15
    hist = _simulate(400_000, hd, hr, years=5, seed=1)
    lt = life_table(hist, 5).set_index("k")
    for H in (1, 3, 5):
        assert lt.at[H, "cif_default"] == pytest.approx(
            closed_form_cif_default(hd, hr, H), abs=0.002
        )


def test_treating_repayment_as_censoring_overstates_default_risk():
    # Kaplan-Meier style: 1 - (1-hd)^H ignores that a repaid loan can no longer
    # default. The competing-risk CIF is smaller, by a margin that is known exactly.
    hd, hr, H = 0.05, 0.15, 5
    naive = 1 - (1 - hd) ** H
    true = closed_form_cif_default(hd, hr, H)
    assert naive > true + 0.05
    hist = _simulate(400_000, hd, hr, years=5, seed=2)
    est = life_table(hist, 5).set_index("k").at[H, "cif_default"]
    assert est == pytest.approx(true, abs=0.002)
    assert est < naive - 0.05


def test_administrative_censoring_is_unbiased_when_censoring_is_independent():
    # Only default (no repayment), constant hazard 0.10, censoring uniform on {1..5}.
    # With censoring independent of the outcome, the estimate of F_d(5) must equal
    # 1 - 0.9^5 for the uncensored population, and it must not count censored loans
    # as survivors (the naive share defaulted by 5 is biased low).
    rng = np.random.default_rng(3)
    n = 400_000
    c = rng.integers(1, 6, n)
    hist = _simulate(n, 0.10, 0.0, years=5, seed=4, censor_at=c)
    lt = life_table(hist, 5).set_index("k")
    truth = 1 - 0.9**5
    assert lt.at[5, "cif_default"] == pytest.approx(truth, abs=0.003)
    naive_share = float((hist["event"] == DEFAULT).mean())
    assert naive_share < truth - 0.05  # censored loans would bias the naive share low


def test_identity_survival_plus_incidences_is_one_without_censoring():
    hd, hr = 0.07, 0.11
    hist = _simulate(100_000, hd, hr, years=8, seed=5)
    lt = life_table(hist, 8).set_index("k")
    total = lt["event_free"] + lt["cif_default"] + lt["cif_repay"]
    assert np.allclose(total.to_numpy(), 1.0, atol=1e-12)


def test_cif_from_hazards_equals_closed_form_exactly():
    hd = np.full((1, 6), 0.04)
    hr = np.full((1, 6), 0.20)
    fd, fr = cif_from_hazards(hd, hr)
    for H in range(1, 7):
        assert fd[0, H - 1] == pytest.approx(
            closed_form_cif_default(0.04, 0.20, H), abs=1e-12
        )
    assert np.all(fd + fr <= 1 + 1e-12)
