"""Model-risk rating rules and report helpers (no data needed)."""

import pandas as pd

from sme_credit.validation import report

RULES = dict(
    auc_low=0.70,
    auc_medium=0.60,
    oe_low=[0.80, 1.25],
    oe_medium=[0.67, 1.50],
    psi_low=0.10,
    psi_medium=0.25,
    auc_width_low=0.02,
    auc_width_medium=0.05,
    withheld_share_high=0.10,
)
GOOD = dict(
    gates_all_passed=True,
    max_single_feature_auc=0.6,
    leakage_limit=0.8,
    auc_lower_min=0.75,
    oe_by_window={"validation": 1.0, "test": 0.95},
    max_feature_psi=0.05,
    max_psi_feature="x",
    auc_width_validation=0.01,
    withheld_share=0.058,  # measured share (fixture); limit 10% is set in configs
    pif_batch_share=0.233,
)


def _ratings(ev):
    r = report.rate(ev, RULES)
    return dict(zip(r["dimension"], r["rating"], strict=True)), r.attrs["overall"]


def test_good_evidence_is_medium_overall_because_of_the_proxy_target():
    ratings, overall = _ratings(GOOD)
    assert ratings["Data and target"] == "MEDIUM"
    assert all(v == "LOW" for k, v in ratings.items() if k != "Data and target")
    assert overall == "MEDIUM"


def test_each_failure_raises_the_overall_rating():
    for key, bad in (
        ("withheld_share", 0.20),
        ("gates_all_passed", False),
        ("max_single_feature_auc", 0.95),
        ("auc_lower_min", 0.55),
        ("oe_by_window", {"test": 0.5}),
        ("max_feature_psi", 3.9),
        ("auc_width_validation", 0.10),
    ):
        _, overall = _ratings({**GOOD, key: bad})
        assert overall == "HIGH", key


def test_withheld_share_above_limit_rates_data_and_target_high():
    ev = {**GOOD, "withheld_share": 0.12}
    r = report.rate(ev, RULES)
    assert (
        dict(zip(r["dimension"], r["rating"], strict=True))["Data and target"] == "HIGH"
    )


def test_missing_withheld_evidence_is_not_rated():
    ev = {k: v for k, v in GOOD.items() if k != "withheld_share"}
    ratings, _ = _ratings(ev)
    assert ratings["Data and target"] == "NOT RATED"


def test_missing_evidence_is_not_rated_and_does_not_hide_other_ratings():
    ev = {k: v for k, v in GOOD.items() if k != "auc_lower_min"}
    ratings, overall = _ratings(ev)
    assert ratings["Discrimination"] == "NOT RATED"
    assert overall == "MEDIUM"


def test_markdown_table_formats_and_marks_missing():
    t = report._table(pd.DataFrame({"a": [0.12345, float("nan")], "b": ["x", "y"]}))
    assert "| 0.123 | x |" in t
    assert "Not Available" in t
