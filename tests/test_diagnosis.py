"""Tests for the out-of-time diagnosis helpers (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from sme_credit.baseline.diagnosis import (
    categorical_drift,
    compare_targets,
    constant_benchmarks,
    decompose_logit,
    independent_primary_target,
    total_variation,
    with_categorical,
    yearly_calibration,
)
from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.model import ModelSpec, build_pipeline, fit_pipeline
from sme_credit.labels import LabelPolicy, label_frame


def _loans(rows: list[dict]) -> pd.DataFrame:
    base = {
        "LoanStatus": "PIF",
        "AsOfDate": "2025-12-31",
        "ApprovalDate": "2000-01-01",
        "FirstDisbursementDate": "2000-01-01",
        "ChargeOffDate": None,
        "PaidInFullDate": None,
        "GrossApproval": 100000.0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_independent_target_rules_on_hand_written_cases():
    df = _loans(
        [
            {"LoanStatus": "PIF"},  # repaid -> 0
            {"LoanStatus": "CHGOFF", "ChargeOffDate": "2003-06-01"},  # within 5y -> 1
            {"LoanStatus": "CHGOFF", "ChargeOffDate": "2008-06-01"},  # after 5y -> 0
            {"LoanStatus": "CHGOFF", "ChargeOffDate": "2005-01-01"},  # exactly 5y -> 1
            {"LoanStatus": "EXEMPT"},  # withheld -> NaN
            {"LoanStatus": "COMMIT"},  # not in the set -> NaN
            {
                "LoanStatus": "PIF",
                "FirstDisbursementDate": "2022-01-01",
            },  # horizon open -> NaN
            {"LoanStatus": "P I F"},  # spaced status is normalised -> 0
            {
                "LoanStatus": "CHGOFF",
                "ChargeOffDate": "1999-06-01",
            },  # before disbursement -> NaN
            {
                "LoanStatus": "CHGOFF",
                "ChargeOffDate": "2026-06-01",
            },  # after as-of date -> NaN
        ]
    )
    y = independent_primary_target(df)
    expected = [0.0, 1.0, 0.0, 1.0, np.nan, np.nan, np.nan, 0.0, np.nan, np.nan]
    for got, want in zip(y, expected, strict=True):
        if np.isnan(want):
            assert np.isnan(got)
        else:
            assert got == want


def test_independent_target_agrees_with_production_labels():
    rng = np.random.default_rng(7)
    n = 400
    starts = pd.to_datetime("1995-01-01") + pd.to_timedelta(
        rng.integers(0, 365 * 15, n), unit="D"
    )
    statuses = rng.choice(["PIF", "CHGOFF", "EXEMPT", "CANCLD", "COMMIT"], size=n)
    charge = starts + pd.to_timedelta(rng.integers(-30, 365 * 9, n), unit="D")
    df = pd.DataFrame(
        {
            "LoanStatus": statuses,
            "AsOfDate": "2025-12-31",
            "ApprovalDate": (starts - pd.Timedelta(days=5)).strftime("%Y-%m-%d"),
            "FirstDisbursementDate": starts.strftime("%Y-%m-%d"),
            "ChargeOffDate": np.where(
                statuses == "CHGOFF", charge.strftime("%Y-%m-%d"), None
            ),
            "PaidInFullDate": None,
            "GrossApproval": 1.0,
        }
    )
    production = label_frame(df, LabelPolicy()).y
    independent = independent_primary_target(df)
    assert compare_targets(production, independent)["disagreements"] == 0
    assert compare_targets(production, independent)[
        "rows_with_independent_label"
    ] == int(production.notna().sum())


def test_compare_targets_counts_a_planted_disagreement():
    sample_y = pd.Series([0.0, 1.0, np.nan])
    indep = pd.Series([0.0, 0.0, np.nan])
    assert compare_targets(sample_y, indep) == {
        "rows": 3,
        "rows_with_independent_label": 2,
        "disagreements": 1,
    }


def test_constant_benchmark_values_are_exact():
    y = np.array([1, 0, 0, 0])
    out = constant_benchmarks(y, 0.25)
    # Brier of constant 0.25 on [1,0,0,0] = mean((y-0.25)^2) = (0.5625 + 3*0.0625)/4
    assert out["brier"] == pytest.approx((0.5625 + 3 * 0.0625) / 4)


def test_total_variation_bounds():
    a = pd.Series({"x": 0.5, "y": 0.5})
    assert total_variation(a, a) == 0.0
    assert total_variation(pd.Series({"x": 1.0}), pd.Series({"y": 1.0})) == 1.0
    assert total_variation(a, pd.Series({"x": 0.75, "y": 0.25})) == pytest.approx(0.25)


def test_categorical_drift_is_zero_for_identical_windows():
    rows = []
    for w in ["development", "validation", "test", "stress"]:
        for level in ["A", "B", "A", None]:
            rows.append({"window": w, "Cat": level})
    df = pd.DataFrame(rows)
    out = categorical_drift(df, ["Cat"])
    assert np.allclose(out["tv_vs_development"], 0.0)


def test_yearly_calibration_gap_is_predicted_minus_observed():
    df = pd.DataFrame(
        {
            "window": ["test"] * 4,
            "ApprovalFY": [2012, 2012, 2013, 2013],
            "y": [1, 0, 0, 0],
        }
    )
    p = np.array([0.4, 0.2, 0.1, 0.1])
    table = yearly_calibration(df, p).set_index("ApprovalFY")
    assert table.loc[2012, "observed_rate"] == pytest.approx(0.5)
    assert table.loc[2012, "mean_predicted"] == pytest.approx(0.3)
    assert table.loc[2012, "gap_predicted_minus_observed"] == pytest.approx(-0.2)


def test_with_categorical_does_not_mutate_the_base():
    base = {"numeric": ["a"], "log_numeric": [], "categorical": ["X", "Y"]}
    variant = with_categorical(base, ["X"])
    assert variant["categorical"] == ["X"]
    assert base["categorical"] == ["X", "Y"]


def _synthetic_model(seed: int = 3):
    rng = np.random.default_rng(seed)
    n = 600
    df = pd.DataFrame(
        {
            "window": rng.choice(["development", "test"], size=n),
            "GrossApproval": rng.lognormal(10, 1, n),
            "SBAGuaranteedApproval": rng.lognormal(9, 1, n),
            "TermInMonths": rng.choice([84, 120, 240], size=n).astype(float),
            "RevolverStatus": rng.choice(["0", "1"], size=n),
            "BorrState": rng.choice(["CA", "NY", "VI"], size=n),
        }
    )
    features = {
        "numeric": ["GrossApproval", "SBAGuaranteedApproval", "TermInMonths"],
        "log_numeric": ["GrossApproval", "SBAGuaranteedApproval"],
        "categorical": ["RevolverStatus", "BorrState"],
    }
    schema = schema_from_config(features)
    eta = 0.3 * np.log(df["GrossApproval"]) - 2.0 + (df["BorrState"] == "VI") * 0.5
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(float)
    pipe = build_pipeline(
        schema, ModelSpec(alpha=0.0, class_weight="none"), seed=1, max_iter=500
    )
    fit_pipeline(pipe, schema, df, df["y"].to_numpy())
    return df, pipe, schema


def test_logit_decomposition_sums_exactly_to_decision_function():
    df, pipe, schema = _synthetic_model()
    table, gap = decompose_logit(pipe, schema, df)
    assert gap < 1e-8
    # Every original feature appears as its own row group.
    assert {
        "GrossApproval",
        "SBAGuaranteedApproval",
        "TermInMonths",
        "RevolverStatus",
        "BorrState",
    } <= set(table.index)
    assert set(table.columns) == {
        "development",
        "test",
    }  # only windows present in the frame


def test_drift_detects_a_planted_distribution_change():
    df = pd.DataFrame(
        {
            "window": ["development"] * 50 + ["test"] * 50,
            "Cat": ["A"] * 50 + ["B"] * 50,
        }
    )
    out = categorical_drift(df, ["Cat"])
    assert out.loc[0, "tv_vs_development"] == pytest.approx(1.0)
