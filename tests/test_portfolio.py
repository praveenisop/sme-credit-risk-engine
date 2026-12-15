"""Portfolio economics: EL split, RAROC, concentration, segment pooling, stress grid."""

import numpy as np
import pandas as pd
import pytest

from sme_credit.risk import portfolio
from sme_credit.risk.engine import Assumptions, Economics, expected_profit


def _a(**kw) -> Assumptions:
    base = dict(
        ccf=1.0,
        lgd_mode="assumed",
        gross_lgd=0.6,
        view="lender",
        guarantee_honoured=1.0,
        lgd_source="test",
    )
    return Assumptions(**{**base, **kw})


ECON = Economics(
    annual_rate=0.11,
    funding_cost=0.05,
    expected_life_years=3.0,
    default_timing=0.5,
    origination_cost=1500.0,
    servicing_cost_per_year=250.0,
    capital_ratio=0.08,
    cost_of_capital=0.12,
)


def test_el_breakdown_adds_up_and_respects_guarantee():
    pd_ = np.array([0.1, 0.2, 0.05])
    approved = np.array([100_000.0, 50_000.0, 0.0])
    guaranteed = np.array([75_000.0, 0.0, 0.0])
    b = portfolio.el_breakdown(pd_, approved, guaranteed, _a())
    assert np.allclose(b["el_gross"], b["el_guarantee_borne"] + b["el_lender"])
    assert b.loc[0, "el_gross"] == pytest.approx(0.1 * 0.6 * 100_000)
    assert b.loc[0, "el_lender"] == pytest.approx(0.1 * 0.6 * 0.25 * 100_000)
    assert b.loc[1, "el_guarantee_borne"] == 0.0  # no guarantee
    assert b.loc[2].sum() == 0.0  # zero exposure
    # Guarantee only half honoured: lender keeps more.
    half = portfolio.el_breakdown(pd_, approved, guaranteed, _a(), honoured=0.5)
    assert half.loc[0, "el_lender"] > b.loc[0, "el_lender"]
    assert half.loc[0, "el_gross"] == pytest.approx(b.loc[0, "el_gross"])


def test_raroc_is_consistent_with_expected_profit():
    pd_ = np.array([0.02, 0.1, 0.3])
    lgd = np.full(3, 0.5)
    ead = np.full(3, 100_000.0)
    r = portfolio.raroc(pd_, lgd, ead, ECON)
    prof = expected_profit(pd_, lgd, ead, ECON)
    capital_years = ECON.capital_ratio * ead * prof["exposure_years"].to_numpy()
    # Profit already deducts the capital charge; RAROC adds it back over capital.
    expected = (
        prof["expected_profit"].to_numpy() + ECON.cost_of_capital * capital_years
    ) / capital_years
    assert np.allclose(r, expected)
    assert r[0] > r[1] > r[2]
    assert np.isnan(portfolio.raroc([0.1], [0.5], [0.0], ECON)[0])


def test_hhi_and_concentration():
    assert portfolio.hhi([1, 1, 1, 1]) == pytest.approx(0.25)
    assert portfolio.hhi([5, 0, 0]) == pytest.approx(1.0)
    assert np.isnan(portfolio.hhi([0, 0]))
    frame = pd.DataFrame(
        {"state": ["A", "A", "B", "C"], "ead": [50.0, 30.0, 10.0, 10.0]}
    )
    c = portfolio.concentration(frame, "state")
    assert c["top1_share"] == pytest.approx(0.8)
    assert c["hhi"] == pytest.approx(0.8**2 + 0.1**2 + 0.1**2)
    assert c["largest_group"] == "A"


def test_segment_el_pools_small_groups_and_keeps_totals():
    frame = pd.DataFrame(
        {
            "seg": ["big"] * 6 + ["tiny"] * 2 + ["small"],
            "ead": np.ones(9),
            "el_gross": np.full(9, 0.1),
            "el_lender": np.full(9, 0.05),
            "pd": np.full(9, 0.1),
        }
    )
    out = portfolio.segment_el(frame, "seg", min_loans=5)
    assert set(out["level"]) == {"big", "other (small)"}
    assert out["loans"].sum() == 9
    assert out["el_lender"].sum() == pytest.approx(0.45)
    assert "tiny" not in set(out["level"])


def test_stress_grid_is_monotone():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.2, 500)
    approved = rng.uniform(1e4, 1e6, 500)
    guaranteed = approved * 0.75
    g = portfolio.stress_grid(
        p, approved, guaranteed, _a(), [0.0, 1.0], [0.0, 0.1], [1.0, 0.5]
    )
    base = g.query("pd_logit_shift == 0 and lgd_add == 0 and guarantee_honoured == 1")
    worst = g.query(
        "pd_logit_shift == 1 and lgd_add == 0.1 and guarantee_honoured == 0.5"
    )
    assert worst["el_rate_lender"].iloc[0] > base["el_rate_lender"].iloc[0]
    # Guarantee honouring does not change gross EL.
    gross = g.groupby(["pd_logit_shift", "lgd_add"])["el_rate_gross"].nunique()
    assert (gross == 1).all()


def test_not_available_register_covers_required_items():
    items = " ".join(r["quantity"] for r in portfolio.NOT_AVAILABLE)
    for key in ("Economic LGD", "Exposure at default", "Recoveries", "default date"):
        assert key in items
    assert all(r["status"] == "Not Available" for r in portfolio.NOT_AVAILABLE)


def test_realised_loss_keeps_zero_and_rejects_unknown_defaults():
    y = np.array([1, 1, 0, 0])
    amounts = np.array([0.0, 500.0, np.nan, 10.0])
    out = portfolio.realised_loss(y, amounts)
    # A recorded zero is a real value; a non-default's amount is irrelevant.
    assert out.tolist() == [0.0, 500.0, 0.0, 0.0]
    with pytest.raises(ValueError, match="unknown, not zero"):
        portfolio.realised_loss(np.array([1, 0]), np.array([np.nan, 5.0]))


def test_realised_loss_rejects_infinite_defaulted_amounts():
    with pytest.raises(ValueError):
        portfolio.realised_loss(np.array([1]), np.array([np.inf]))


def test_realised_loss_missing_non_default_is_zero():
    out = portfolio.realised_loss(np.array([0, 0]), np.array([np.nan, np.nan]))
    assert out.tolist() == [0.0, 0.0]
