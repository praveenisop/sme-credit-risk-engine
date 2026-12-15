"""Tests for the credit-risk engine (pure arithmetic, no data)."""

import json
from pathlib import Path

import numpy as np
import pytest

from sme_credit.risk.engine import (
    Assumptions,
    Economics,
    breakeven_pd,
    decide,
    expected_loss,
    expected_profit,
    exposure_at_default,
    guarantee_share,
    load_config,
    loss_given_default,
    scenario_table,
    sensitivity_grid,
    shift_pd,
)

ROOT = Path(__file__).resolve().parents[1]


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


def test_expected_loss_is_the_product():
    assert expected_loss([0.1], [0.5], [100_000])[0] == pytest.approx(5_000)


@pytest.mark.parametrize(
    "pd_, lgd", [([1.2], [0.5]), ([0.1], [-0.1]), ([np.nan], [0.5])]
)
def test_expected_loss_rejects_invalid_inputs(pd_, lgd):
    with pytest.raises(ValueError):
        expected_loss(pd_, lgd, [1.0])


def test_negative_exposure_is_rejected():
    with pytest.raises(ValueError):
        exposure_at_default([-1.0], _a())


def test_severity_proxy_must_pair_with_full_ccf():
    with pytest.raises(ValueError, match="ccf"):
        _a(lgd_mode="severity_proxy", ccf=0.8)


def test_unknown_modes_are_rejected():
    with pytest.raises(ValueError):
        _a(lgd_mode="model")
    with pytest.raises(ValueError):
        _a(view="sba")


def test_lender_view_removes_the_honoured_guarantee():
    g = guarantee_share([100.0, 100.0, 0.0], [75.0, 0.0, 0.0])
    np.testing.assert_allclose(g, [0.75, 0.0, 0.0])
    lender = loss_given_default(g, _a())
    np.testing.assert_allclose(lender, [0.6 * 0.25, 0.6, 0.6])
    half = loss_given_default(g, _a(guarantee_honoured=0.5))
    assert half[0] == pytest.approx(0.6 * (1 - 0.375))
    gross = loss_given_default(g, _a(view="gross"))
    np.testing.assert_allclose(gross, 0.6)


def test_lgd_add_on_is_capped_at_one():
    assert loss_given_default([0.0], _a(view="gross"), lgd_add=0.9)[0] == 1.0


def test_pd_shift_multiplies_the_odds():
    np.testing.assert_allclose(shift_pd([0.2], 0.0), [0.2])
    p = shift_pd([0.2], np.log(2.0))[0]
    assert p / (1 - p) == pytest.approx(2 * 0.25)


def test_breakeven_pd_gives_zero_profit_and_matches_decision():
    ead = np.array([50_000.0, 250_000.0, 1_000_000.0])
    lgd = np.array([0.2, 0.4, 0.6])
    star = breakeven_pd(lgd, ead, ECON)
    profit = expected_profit(star, lgd, ead, ECON)["expected_profit"].to_numpy()
    inside = (star > 0) & (star < 1)
    np.testing.assert_allclose(profit[inside], 0.0, atol=1e-6)
    assert decide(star * 0.9, lgd, ead, ECON)[inside].all()
    assert not decide(np.minimum(star * 1.1, 1), lgd, ead, ECON)[inside].any()


def test_unprofitable_carry_gives_zero_breakeven():
    costly = Economics(**{**ECON.__dict__, "origination_cost": 1e9})
    assert breakeven_pd([0.5], [10_000.0], costly)[0] == 0.0


def test_scenarios_are_monotone():
    rng = np.random.default_rng(0)
    pd_ = rng.uniform(0.01, 0.2, 500)
    approved = rng.uniform(1e4, 1e6, 500)
    scen = {
        "baseline": {},
        "adverse": {"pd_logit_shift": 0.5, "lgd_add": 0.05},
        "severe": {"pd_logit_shift": 1.0, "lgd_add": 0.1},
    }
    t = scenario_table(pd_, approved, approved * 0.5, _a(), scen).set_index("scenario")
    assert (
        t.loc["baseline", "el_rate"]
        < t.loc["adverse", "el_rate"]
        < t.loc["severe", "el_rate"]
    )


def test_sensitivity_grid_shape_and_monotonicity():
    g = sensitivity_grid(
        [0.05, 0.1], [1e5, 2e5], [5e4, 1e5], _a(), [-0.5, 0.0, 0.5], [0.0, 0.1]
    )
    assert len(g) == 6
    for _add, part in g.groupby("lgd_add"):
        assert part.sort_values("pd_logit_shift")["el_rate"].is_monotonic_increasing


def test_load_config_resolves_the_measured_proxy(tmp_path):
    (tmp_path / "reports/phase4").mkdir(parents=True)
    (tmp_path / "reports/phase4/severity_proxy.json").write_text(
        json.dumps({"primary_training_FY1991_2003": {"amount_weighted": 0.63}})
    )
    a, e, scen = load_config(ROOT / "configs/risk.toml", root=tmp_path)
    assert a.gross_lgd == pytest.approx(0.63)
    assert a.lgd_source.startswith("Measured proxy")
    assert set(scen) == {"baseline", "adverse", "severe"}
    assert e.expected_life_years > 0


def _econ(life, horizon=5.0):
    from sme_credit.risk.engine import Economics

    return Economics(
        annual_rate=0.11,
        funding_cost=0.05,
        expected_life_years=life,
        default_timing=0.5,
        origination_cost=1500.0,
        servicing_cost_per_year=250.0,
        capital_ratio=0.08,
        cost_of_capital=0.10,
        hurdle=0.0,
        pd_horizon_years=horizon,
    )


def test_loan_life_pd_is_identity_at_the_horizon_and_closed_form_otherwise():
    from sme_credit.risk import engine

    assert float(engine.loan_life_pd(0.10, _econ(5.0))) == pytest.approx(0.10)
    # Regression (horizon mismatch): a 3-year life must not use the 5-year PD.
    assert float(engine.loan_life_pd(0.10, _econ(3.0))) == pytest.approx(1 - 0.9**0.6)
    assert float(engine.loan_life_pd(0.10, _econ(3.0))) < 0.10


def test_horizon_pd_round_trip():
    from sme_credit.risk import engine

    e = _econ(3.0)
    back = engine.horizon_pd_from_life(engine.loan_life_pd(np.array([0.02, 0.2]), e), e)
    assert np.allclose(back, [0.02, 0.2])


def test_expected_loss_covers_the_same_years_as_the_carry():
    from sme_credit.risk import engine

    e = _econ(3.0)
    ead = np.array([100_000.0])
    prof = engine.expected_profit(np.array([0.10]), np.array([0.6]), ead, e)
    life_pd = engine.loan_life_pd(np.array([0.10]), e)[0]
    assert prof["pd_life"].iloc[0] == pytest.approx(life_pd)
    assert prof["expected_loss_life"].iloc[0] == pytest.approx(
        0.6 * 100_000.0 * life_pd
    )
    # The old definition used the five-year PD with a three-year carry.
    assert prof["expected_loss_life"].iloc[0] < 0.6 * 100_000.0 * 0.10


def test_breakeven_pd_is_on_the_five_year_scale_and_gives_zero_profit():
    from sme_credit.risk import engine

    e = _econ(3.0)
    ead = np.array([200_000.0])
    star = engine.breakeven_pd(np.array([0.6]), ead, e)
    prof = engine.expected_profit(star, np.array([0.6]), ead, e)["expected_profit"]
    assert prof.iloc[0] == pytest.approx(e.hurdle, abs=1e-6)
    assert 0.0 < star[0] < 1.0
