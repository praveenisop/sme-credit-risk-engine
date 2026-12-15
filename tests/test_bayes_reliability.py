"""Tests for the Phase 5 Bayesian reliability study (v2)."""

import numpy as np
import pytest

from sme_credit.modelling.bayes import Bands, Posterior, aggregate
from sme_credit.modelling.bayes_reliability import (
    convergence_verdict,
    interval_widths,
    predictive_group_check,
)
from test_bayes import _loans  # tests/ is on sys.path (pytest prepend mode)

CFG = {"rhat_limit": 1.01, "ess_bulk_min": 400}
GOOD = {"max_r_hat": 1.002, "min_ess_bulk": 900, "min_ess_tail": 800, "divergences": 0}


def test_verdict_requires_every_criterion():
    ok = convergence_verdict(GOOD, {"bfmi_min": 0.8}, CFG)
    assert ok["converged"] and all(ok["checks"].values())
    for bad in (
        {"max_r_hat": 1.02},
        {"min_ess_bulk": 200},
        {"min_ess_tail": 100},
        {"divergences": 3},
    ):
        v = convergence_verdict({**GOOD, **bad}, {"bfmi_min": 0.8}, CFG)
        assert not v["converged"], bad
    assert not convergence_verdict(GOOD, {"bfmi_min": 0.1}, CFG)["converged"]


def _posterior(df, seed=0):
    bands = Bands.fit(df)
    X, names = bands.design(bands.transform(df))
    rng = np.random.default_rng(seed)
    return Posterior(
        bands,
        np.full(50, -2.0),
        rng.normal(0, 0.05, (50, X.shape[1])),
        rng.normal(0, 0.2, (50, len(bands.states))),
        np.full(50, 0.3),
        names,
    )


def test_group_check_suppresses_small_groups_and_counts_defaults():
    df = _loans(3000, 7)
    post = _posterior(df)
    out = predictive_group_check(post, df, "BorrState", seed=1, min_rows=900)
    assert set(out["level"]) <= {"CA", "NY", "TX"}
    assert (out["rows"] >= 900).all()
    for _, r in out.iterrows():
        assert (
            r["observed_defaults"] == df.loc[df["BorrState"] == r["level"], "y"].sum()
        )
        assert r["pred_lo90"] <= r["pred_mean"] <= r["pred_hi90"]


def test_unseen_states_get_wider_intervals():
    df = _loans(3000, 8)
    post = _posterior(df)
    new = df.copy()
    new.loc[new.index[:1500], "BorrState"] = "ZZ"  # never seen in training
    w = interval_widths(post, new, seed=1)
    seen = w[w["state_seen_in_training"] == "seen"]["width_median"].median()
    unseen = w[w["state_seen_in_training"] == "unseen"]["width_median"].median()
    assert unseen > seen


def test_sampler_diagnostics_and_prior_predictive_on_a_small_fit():
    pytest.importorskip("pymc")
    from sme_credit.modelling.bayes import fit
    from sme_credit.modelling.bayes_reliability import (
        prior_predictive,
        sampler_diagnostics,
        worst_parameters,
    )

    df = _loans(4000, 9)
    bands = Bands.fit(df)
    cells = aggregate(bands.transform(df), df["y"].to_numpy())
    model, idata = fit(
        cells,
        bands,
        prior_beta=1.0,
        prior_sigma=0.5,
        draws=200,
        tune=200,
        chains=2,
        seed=1,
        target_accept=0.95,
    )
    s = sampler_diagnostics(idata)
    assert {"bfmi_min", "divergences", "step_size_mean"} <= set(s)
    worst = worst_parameters(idata, k=5)
    assert len(worst) == 5 and worst["r_hat"].is_monotonic_decreasing
    pp = prior_predictive(model, cells, draws=100, seed=1)
    lo, mid, hi = pp["portfolio_default_rate_q05_q50_q95"]
    assert 0 <= lo <= mid <= hi <= 1
    assert pp["observed_training_rate"] == pytest.approx(df["y"].mean())
