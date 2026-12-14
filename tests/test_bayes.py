"""Tests for the Bayesian challenger (numpy parts always; PyMC if installed)."""

import numpy as np
import pandas as pd
import pytest

from sme_credit.modelling.bayes import FACTORS, Bands, Posterior, aggregate


def _loans(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gross = rng.lognormal(11, 1, n)
    df = pd.DataFrame(
        {
            "GrossApproval": gross,
            "SBAGuaranteedApproval": gross * rng.uniform(0.5, 0.9, n),
            "TermInMonths": rng.choice([60.0, 84.0, 120.0, 300.0], n),
            "BusinessType": rng.choice(["CORPORATION", "INDIVIDUAL", ""], n),
            "RevolverStatus": rng.choice(["0", "1"], n),
            "FranchiseStatus": rng.choice(["coded", "unknown"], n),
            "ProcessingMethod": rng.choice(list("ABCDEFGH"), n),
            "BorrState": rng.choice(["CA", "NY", "TX"], n),
        }
    )
    df["y"] = (rng.random(n) < 0.1 + 0.1 * (df["BorrState"] == "TX")).astype(int)
    return df


def test_aggregation_preserves_loans_and_defaults():
    df = _loans(2000, 1)
    bands = Bands.fit(df)
    cells = aggregate(bands.transform(df), df["y"].to_numpy())
    assert cells["n"].sum() == len(df)
    assert cells["k"].sum() == df["y"].sum()
    assert (cells["k"] <= cells["n"]).all()


def test_bands_use_training_levels_and_group_rare_processing_methods():
    df = _loans(2000, 2)
    bands = Bands.fit(df)
    assert len(bands.processing_levels) == 6
    banded = bands.transform(df)
    assert set(banded["ProcessingMethod"]) <= set(bands.processing_levels) | {"other"}
    assert banded["BusinessType"].isin(["CORPORATION", "INDIVIDUAL", "unknown"]).all()


def test_design_uses_reference_level_and_unseen_levels_are_zero():
    df = _loans(500, 3)
    bands = Bands.fit(df)
    probe = df.head(2).copy()
    probe["BusinessType"] = "NEW TYPE"
    X, names = bands.design(bands.transform(probe))
    bt = [i for i, n in enumerate(names) if n.startswith("BusinessType=")]
    assert X[:, bt].sum() == 0
    assert len(names) == sum(len(bands.levels[f]) - 1 for f in FACTORS)


def test_unseen_state_gets_index_minus_one_and_wider_interval():
    df = _loans(500, 4)
    bands = Bands.fit(df)
    X, names = bands.design(bands.transform(df.head(1)))
    rng = np.random.default_rng(0)
    draws = 300
    post = Posterior(
        bands=bands,
        alpha=rng.normal(-2, 0.01, draws),
        beta=np.zeros((draws, len(names))),
        u=np.zeros((draws, len(bands.states))),
        sigma=np.full(draws, 0.8),
        coef_names=names,
    )
    seen = df.head(1).copy()
    unseen = seen.copy()
    unseen["BorrState"] = "ZZ"
    assert bands.state_index(bands.transform(unseen))[0] == -1
    w_seen = post.interval(seen).eval("hi - lo").iloc[0]
    w_unseen = post.interval(unseen).eval("hi - lo").iloc[0]
    assert w_unseen > 5 * w_seen


def test_chunked_prediction_matches_unchunked():
    df = _loans(25_000, 5)
    bands = Bands.fit(df)
    _, names = bands.design(bands.transform(df.head(1)))
    rng = np.random.default_rng(1)
    post = Posterior(
        bands,
        rng.normal(-2, 0.1, 50),
        rng.normal(0, 0.1, (50, len(names))),
        rng.normal(0, 0.2, (50, len(bands.states))),
        np.full(50, 0.2),
        names,
    )
    np.testing.assert_allclose(post.predict_proba(df), post.draws(df).mean(axis=0))


def test_pymc_fit_recovers_state_effect_and_reports_diagnostics():
    pytest.importorskip("pymc")
    from sme_credit.modelling.bayes import diagnostics, fit

    df = _loans(6000, 6)
    bands = Bands.fit(df)
    cells = aggregate(bands.transform(df), df["y"].to_numpy())
    _, idata = fit(
        cells,
        bands,
        prior_beta=1.0,
        prior_sigma=0.5,
        draws=300,
        tune=300,
        chains=2,
        seed=1,
    )
    post = Posterior.from_idata(idata, bands, keep=200, seed=1)
    u = dict(zip(bands.states, post.u.mean(0), strict=True))
    assert u["TX"] > u["CA"] and u["TX"] > u["NY"]  # TX has the higher planted rate
    diag = diagnostics(idata)
    assert diag["max_r_hat"] < 1.05
    assert diag["draws_total"] == 600
