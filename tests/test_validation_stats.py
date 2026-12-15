"""Validation statistics on synthetic data with known answers."""

import numpy as np
import pandas as pd
import pytest

from sme_credit.validation import loan_dates
from sme_credit.validation import stats as vs
from sme_credit.validation.run import benchmarks, paired_difference


def _calibrated(n=200_000, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.01, 0.3, n)
    y = (rng.random(n) < p).astype(float)
    return y, p


def test_citl_is_zero_for_calibrated_and_recovers_a_known_shift():
    y, p = _calibrated()
    assert abs(vs.calibration_in_the_large(y, p)) < 0.02
    # Doubling the odds of every prediction: the offset model must find -log(2).
    odds = p / (1 - p) * 2
    p2 = odds / (1 + odds)
    assert vs.calibration_in_the_large(y, p2) == pytest.approx(-np.log(2), abs=0.02)


def test_full_metrics_on_calibrated_scores():
    y, p = _calibrated()
    m = vs.full_metrics(y, p)
    assert m["oe_ratio"] == pytest.approx(1.0, abs=0.02)
    assert m["calibration_slope"] == pytest.approx(1.0, abs=0.05)
    assert 0.5 < m["roc_auc"] < 1


def test_brier_skill_reference_points():
    y, p = _calibrated(20_000)
    assert vs.brier_skill(y, p, p) == pytest.approx(0.0)
    assert vs.brier_skill(y, y, p) == pytest.approx(1.0)
    assert vs.brier_skill(y, p, y.mean()) > 0  # informative beats constant


def test_block_bootstrap_moves_blocks_together_and_keeps_strata():
    n = 4000
    blocks = np.repeat(np.arange(40), n // 40)
    strata = (blocks >= 30).astype(int)  # 30 blocks in stratum 0, 10 in stratum 1
    y = strata.astype(float)  # the statistic below = share of stratum-1 rows

    def share(yy, pp):
        return {"share": float(yy.mean())}

    out = vs.block_bootstrap(y, y, blocks, share, strata=strata, replicates=200, seed=1)
    # Stratified resampling keeps 10 of 40 equal blocks in stratum 1: share fixed.
    assert out.loc["share", "lo"] == pytest.approx(0.25)
    assert out.loc["share", "hi"] == pytest.approx(0.25)
    assert out.loc["share", "blocks"] == 40
    unstrat = vs.block_bootstrap(y, y, blocks, share, replicates=200, seed=1)
    assert unstrat.loc["share", "hi"] > unstrat.loc["share", "lo"]


def test_block_bootstrap_is_wider_than_row_bootstrap_under_block_correlation():
    rng = np.random.default_rng(3)
    blocks = np.repeat(np.arange(30), 400)
    level = rng.uniform(0.02, 0.2, 30)[blocks]  # shared shock per block
    y = (rng.random(len(blocks)) < level).astype(float)
    p = np.full(len(y), y.mean())

    def rate(yy, pp):
        return {"rate": float(yy.mean())}

    blk = vs.block_bootstrap(y, p, blocks, rate, replicates=300, seed=2)
    row = vs.block_bootstrap(y, p, np.arange(len(y)), rate, replicates=300, seed=2)
    assert blk.loc["rate", "sd"] > 3 * row.loc["rate", "sd"]


def test_wilson_interval_properties():
    lo, hi = vs.wilson(np.array([0, 50]), np.array([100, 100]))
    assert lo[0] == pytest.approx(0.0, abs=1e-12) and hi[0] > 0
    assert lo[1] < 0.5 < hi[1]


def test_reliability_bins_and_coverage():
    y, p = _calibrated(100_000)
    rel = vs.reliability(y, p, bins=10)
    assert len(rel) == 10 and rel["n"].sum() == len(y)
    assert rel["inside_interval"].mean() >= 0.7


def test_threshold_table_uses_fixed_cutoffs():
    y = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=float)
    p = np.array([0.9, 0.2, 0.8, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1])
    t = vs.threshold_table(y, p, {0.2: 0.5}).iloc[0]
    assert t["reject_rate"] == pytest.approx(0.2)
    assert t["default_capture"] == pytest.approx(0.5)
    assert t["precision"] == pytest.approx(0.5)
    assert t["approved_default_rate"] == pytest.approx(1 / 8)
    cuts = vs.cutoffs_from_validation(np.linspace(0, 1, 101), [0.1])
    assert cuts[0.1] == pytest.approx(0.9)


def test_segment_calibration_suppresses_small_or_low_default_groups():
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(
        {"g": ["big"] * 5000 + ["small"] * 100 + ["fewdefaults"] * 2000}
    )
    y = np.r_[(rng.random(5000) < 0.1), (rng.random(100) < 0.1), np.zeros(2000)].astype(
        float
    )
    y[5100:5105] = 1  # 5 defaults < 20
    p = np.full(len(y), 0.1)
    out = vs.segment_calibration(
        frame, y, p, "g", min_loans=500, min_defaults=20
    ).set_index("level")
    assert not out.loc["big", "suppressed"]
    assert out.loc["small", "suppressed"] and out.loc["fewdefaults", "suppressed"]
    assert np.isnan(out.loc["small"].get("observed_rate", np.nan))
    assert out.loc["small", "loans"] == 100


def test_last_matured_cohort_benchmark_uses_year_minus_six():
    df = pd.DataFrame(
        {
            "ApprovalFY": np.repeat([2003, 2009], 100),
            "y": np.r_[np.ones(10), np.zeros(90), np.zeros(100)],
        }
    )
    masks = {
        "validation": (df["ApprovalFY"] == 2009).to_numpy(),
        "test": np.zeros(200, bool),
        "stress": np.zeros(200, bool),
    }
    b = benchmarks(df, masks, champion_training_rate=0.13)
    assert np.allclose(b["validation"]["last_matured_cohort"], 0.10)
    assert np.allclose(b["validation"]["training_prior"], 0.13)
    assert np.allclose(b["validation"]["window_oracle"], 0.0)


def test_join_dates_is_one_to_one_and_complete():
    sample = pd.DataFrame(
        {"source_file": ["a", "a"], "source_row": [1, 2], "y": [0, 1]}
    )
    dates = pd.DataFrame(
        {
            "source_file": ["a", "a", "b"],
            "source_row": [1, 2, 1],
            "LoanStatus": ["PIF", "CHGOFF", "PIF"],
        }
    )
    out = loan_dates.join_dates(sample, dates)
    assert list(out["LoanStatus"]) == ["PIF", "CHGOFF"]
    with pytest.raises(ValueError, match="no match"):
        loan_dates.join_dates(sample.assign(source_row=[1, 9]), dates)


def test_paired_difference_is_zero_for_identical_models_and_detects_a_better_one():
    y, p = _calibrated(n=5_000, seed=3)
    blocks = np.repeat(np.arange(100), 50)
    strata = blocks // 10
    same = paired_difference(y, p, p, blocks, strata, replicates=20, seed=0)
    for r in same:
        assert r["difference"] == 0.0 and r["lo"] == 0.0 and r["hi"] == 0.0
    noisy = np.clip(p + np.random.default_rng(1).normal(0, 0.08, len(p)), 0.001, 0.999)
    worse = {
        r["metric"]: r for r in paired_difference(y, noisy, p, blocks, strata, 20, 0)
    }
    assert worse["log_loss"]["lo"] > 0  # the noisy model is worse on every replicate
    assert worse["roc_auc"]["hi"] < 0


# --- Statistical-property tests (simulated data with known parameters) -----------
# Simulated: loans are drawn from a stated process. Each test checks an estimator's
# statistical behaviour (recovery, nominal coverage, width ordering), not only that
# the code runs.


def test_calibration_slope_recovers_a_known_slope():
    # Simulated: logit P(y=1) = a + 0.7 * logit(p). The slope must be near 0.7.
    rng = np.random.default_rng(11)
    p = rng.uniform(0.02, 0.4, 200_000)
    z = -0.3 + 0.7 * vs.logit(p)
    y = (rng.random(p.size) < 1 / (1 + np.exp(-z))).astype(float)
    slope = vs.full_metrics(y, p)["calibration_slope"]
    assert slope == pytest.approx(0.7, abs=0.02)


def _clustered_sample(rng, months=60, per_month=70, sd=0.5):
    """Simulated: 60 approval months, a shared logit shock per month (sd 0.5)."""
    month = np.repeat(np.arange(months), per_month)
    shock = rng.normal(0.0, sd, months)[month]
    p_true = 1 / (1 + np.exp(-(np.log(0.1 / 0.9) + shock)))
    y = (rng.random(month.size) < p_true).astype(float)
    return y, month


def test_block_rate_interval_covers_the_marginal_rate_under_clustering():
    # Simulated: the target is the marginal default rate E[expit(logit(0.1) + shock)],
    # computed by Monte Carlo. Nominal 95% intervals should cover it about 95% of
    # the time; naive Wilson intervals (independent loans) should cover it less often.
    shocks = np.random.default_rng(5).normal(0.0, 0.5, 2_000_000)
    target = float(np.mean(1 / (1 + np.exp(-(np.log(0.1 / 0.9) + shocks)))))
    rng = np.random.default_rng(21)
    block_hits = wilson_hits = 0
    sims = 200
    for s in range(sims):
        y, month = _clustered_sample(rng)
        g = vs.grouped_rate_interval(
            y,
            month,
            month // 12,
            np.zeros(len(y)),
            replicates=300,
            seed=s,
        ).iloc[0]
        block_hits += g["block_lo"] <= target <= g["block_hi"]
        lo, hi = vs.wilson(np.array([y.sum()]), np.array([len(y)]))
        wilson_hits += lo[0] <= target <= hi[0]
    block_cov, wilson_cov = block_hits / sims, wilson_hits / sims
    # Monte Carlo error with 200 simulations is about 0.015.
    assert 0.88 <= block_cov <= 0.99, block_cov
    assert wilson_cov < block_cov - 0.05, (wilson_cov, block_cov)


def test_grouped_rate_point_estimates_equal_the_observed_group_rates():
    rng = np.random.default_rng(3)
    y, month = _clustered_sample(rng, months=24, per_month=50)
    group = (np.arange(y.size) % 3).astype(str)
    g = vs.grouped_rate_interval(y, month, None, group, replicates=100, seed=0)
    for level in ("0", "1", "2"):
        mask = group == level
        assert g.at[level, "observed_rate"] == pytest.approx(y[mask].mean())
        assert (
            g.at[level, "block_lo"]
            <= g.at[level, "observed_rate"]
            <= g.at[level, "block_hi"]
        )


def test_reliability_block_intervals_are_wider_than_naive_under_clustering():
    # Simulated: with a shared monthly shock, the pooled observed rate is more
    # uncertain than a binomial (independent-loan) interval says. Bins split each
    # month across deciles, so the per-bin claim is only checked on average.
    rng = np.random.default_rng(8)
    y, month = _clustered_sample(rng, months=60, per_month=70)
    p = np.full(y.size, 0.1) + rng.uniform(-0.01, 0.01, y.size)
    pooled = vs.grouped_rate_interval(
        y, month, month // 12, np.zeros(y.size), replicates=300, seed=2
    ).iloc[0]
    naive_lo, naive_hi = vs.wilson(np.array([y.sum()]), np.array([y.size]))
    assert pooled["block_hi"] - pooled["block_lo"] > float(naive_hi[0] - naive_lo[0])
    rel = vs.reliability(y, p, 10, blocks=month, strata=month // 12, replicates=300)
    block_w = (rel["observed_hi"] - rel["observed_lo"]).mean()
    naive_w = (rel["naive_hi"] - rel["naive_lo"]).mean()
    assert block_w > naive_w


def test_refit_interval_is_wider_than_fixed_calibrator_interval():
    # Simulated: a small calibration sample makes the isotonic map itself noisy.
    # A fixed-map bootstrap ignores that noise; the refit bootstrap must include it.
    rng = np.random.default_rng(17)
    n = 4_000
    raw = rng.uniform(0.02, 0.4, 2 * n)
    y = (rng.random(2 * n) < 0.5 * raw + 0.5 * raw**2).astype(float)
    cal_raw, cal_y, cal_blocks = raw[:n], y[:n], rng.integers(0, 40, n)
    ev_raw, ev_y, ev_blocks = raw[n:], y[n:], rng.integers(0, 40, n)
    years_c = cal_blocks // 10
    years_e = ev_blocks // 10
    from sme_credit.modelling.calibration import Calibrator

    fixed_cal = Calibrator("isotonic").fit(cal_raw, cal_y)
    fixed_p = fixed_cal.transform(ev_raw)

    def citl_only(yy, pp):
        return {"citl": vs.calibration_in_the_large(yy, pp)}

    fixed = vs.block_bootstrap(
        ev_y,
        fixed_p,
        ev_blocks,
        citl_only,
        strata=years_e,
        replicates=150,
        seed=1,
    )
    refit = vs.refit_calibration_bootstrap(
        cal_raw,
        cal_y,
        cal_blocks,
        years_c,
        ev_raw,
        ev_y,
        ev_blocks,
        years_e,
        method="isotonic",
        metric=citl_only,
        replicates=150,
        seed=1,
    )
    fixed_width = float(fixed.loc["citl", "hi"] - fixed.loc["citl", "lo"])
    refit_width = float(refit.loc["citl", "hi"] - refit.loc["citl", "lo"])
    assert refit_width > fixed_width
