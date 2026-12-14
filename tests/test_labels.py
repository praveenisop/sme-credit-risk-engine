"""Tests for outcome labels, on SYNTHETIC rows only. AsOfDate is 2026-09-30."""

import pandas as pd
import pytest

from sme_credit.labels import LabelPolicy, label_frame

ASOF = "2026-09-30"


def _frame(*rows: dict) -> pd.DataFrame:
    base = {
        "AsOfDate": ASOF,
        "ApprovalDate": "2014-12-01",
        "ApprovalFY": "2015",
        "FirstDisbursementDate": "2015-01-01",
        "LoanStatus": "PIF",
        "ChargeOffDate": "",
        "PaidInFullDate": "",
    }
    return pd.DataFrame([{**base, **r} for r in rows]).astype(str)


def _reason(policy: LabelPolicy | None = None, **row) -> str:
    policy = policy or LabelPolicy()
    return label_frame(_frame(row), policy)["reason"].iloc[0]


def test_repaid_loan_is_zero():
    out = label_frame(_frame({"LoanStatus": "PIF"}), LabelPolicy())
    assert out["reason"].iloc[0] == "included_repaid"
    assert out["y"].iloc[0] == 0.0


def test_spaced_pif_status_is_normalised():
    assert _reason(LoanStatus="P I F") == "included_repaid"


def test_charge_off_within_horizon_is_one():
    assert _reason(LoanStatus="CHGOFF", ChargeOffDate="2017-03-01") == (
        "included_default"
    )


def test_charge_off_exactly_on_horizon_end_is_one():
    # Disbursed 2015-01-01, horizon end 2020-01-01 (inclusive).
    assert _reason(LoanStatus="CHGOFF", ChargeOffDate="2020-01-01") == (
        "included_default"
    )


def test_charge_off_after_horizon_is_zero():
    row = _frame({"LoanStatus": "CHGOFF", "ChargeOffDate": "2020-06-01"})
    out = label_frame(row, LabelPolicy())
    assert out["reason"].iloc[0] == "included_no_default"
    assert out["y"].iloc[0] == 0.0


def test_incomplete_horizon_is_excluded_under_primary_rule():
    # Disbursed 2022-01-01: horizon ends 2027-01-01, after AsOfDate.
    assert _reason(
        FirstDisbursementDate="2022-01-01",
        LoanStatus="CHGOFF",
        ChargeOffDate="2023-01-01",
    ) == ("excluded_horizon_incomplete")


def test_observed_events_rule_keeps_observed_default_in_incomplete_horizon():
    policy = LabelPolicy(horizon_rule="observed_events")
    assert _reason(
        policy,
        FirstDisbursementDate="2022-01-01",
        LoanStatus="CHGOFF",
        ChargeOffDate="2023-01-01",
    ) == ("included_default")


def test_exempt_outcome_is_excluded_not_zero():
    out = label_frame(_frame({"LoanStatus": "EXEMPT"}), LabelPolicy())
    assert out["reason"].iloc[0] == "excluded_outcome_withheld"
    assert pd.isna(out["y"].iloc[0])


def test_exempt_bounds_assign_zero_and_one():
    assert _reason(LabelPolicy(exempt="as_zero"), LoanStatus="EXEMPT") == (
        "included_exempt_as_zero"
    )
    out = label_frame(_frame({"LoanStatus": "EXEMPT"}), LabelPolicy(exempt="as_one"))
    assert out["y"].iloc[0] == 1.0


@pytest.mark.parametrize("status", ["CANCLD", "COMMIT"])
def test_never_disbursed_loans_are_not_exposed(status: str):
    assert _reason(LoanStatus=status, FirstDisbursementDate="") == (
        "excluded_not_exposed"
    )


def test_unknown_status_is_excluded():
    assert _reason(LoanStatus="XYZ") == "excluded_unknown_status"


def test_missing_disbursement_is_excluded_then_recovered_by_fallback():
    row = {"LoanStatus": "PIF", "FirstDisbursementDate": ""}
    assert _reason(**row) == "excluded_no_start_date"
    policy = LabelPolicy(origin="disbursement_or_approval")
    assert _reason(policy, **row) == "included_repaid"


def test_charge_off_without_date_is_excluded():
    assert _reason(LoanStatus="CHGOFF", ChargeOffDate="") == (
        "excluded_chargeoff_no_date"
    )


def test_charge_off_after_as_of_date_is_excluded():
    # The primary rule would exclude this as an incomplete horizon first, so the
    # after-AsOfDate rule is tested with the observed-events policy.
    policy = LabelPolicy(horizon_rule="observed_events")
    assert _reason(
        policy,
        LoanStatus="CHGOFF",
        FirstDisbursementDate="2015-01-01",
        ChargeOffDate="2026-10-05",
    ) == ("excluded_chargeoff_after_asof")


def test_charge_off_before_disbursement_is_excluded():
    assert _reason(LoanStatus="CHGOFF", ChargeOffDate="2014-06-01") == (
        "excluded_chargeoff_before_start"
    )


def test_negative_lag_rule_is_optional():
    row = {"ApprovalDate": "2015-03-01", "FirstDisbursementDate": "2015-02-01"}
    assert _reason(**row) == "included_repaid"
    assert _reason(LabelPolicy(exclude_negative_lag=True), **row) == (
        "excluded_disbursed_before_approval"
    )


def test_pif_batch_rule_is_optional():
    row = {"PaidInFullDate": "2005-07-31"}
    assert _reason(**row) == "included_repaid"
    assert _reason(LabelPolicy(exclude_pif_batch=True), **row) == (
        "excluded_pif_batch_date"
    )


def test_primary_label_does_not_depend_on_paid_in_full_date():
    """PIF is y=0 whatever its date, so the 2005 batch cannot move the primary label."""
    a = label_frame(_frame({"PaidInFullDate": ""}), LabelPolicy())
    b = label_frame(_frame({"PaidInFullDate": "2005-05-31"}), LabelPolicy())
    assert a["y"].iloc[0] == b["y"].iloc[0] == 0.0


def test_charge_off_without_date_can_be_coded_either_way():
    row = {"LoanStatus": "CHGOFF", "ChargeOffDate": ""}
    as_default = label_frame(_frame(row), LabelPolicy(chargeoff_no_date="as_default"))
    as_nondefault = label_frame(
        _frame(row), LabelPolicy(chargeoff_no_date="as_nondefault")
    )
    assert as_default["y"].iloc[0] == 1.0
    assert as_nondefault["y"].iloc[0] == 0.0


def test_charge_off_anomaly_can_be_treated_as_default():
    policy = LabelPolicy(chargeoff_anomaly="as_default", horizon_rule="observed_events")
    assert _reason(
        policy,
        LoanStatus="CHGOFF",
        FirstDisbursementDate="2015-01-01",
        ChargeOffDate="2026-10-05",
    ) == ("included_default_anomaly")
    assert _reason(
        LabelPolicy(chargeoff_anomaly="as_default"),
        LoanStatus="CHGOFF",
        ChargeOffDate="2014-06-01",
    ) == ("included_default_anomaly")


def test_unknown_missing_outcome_policy_is_rejected():
    with pytest.raises(ValueError):
        label_frame(_frame({"LoanStatus": "PIF"}), LabelPolicy(chargeoff_no_date="x"))
