"""Tests for the chunked audit, on small SYNTHETIC files.

Every record here is simulated. The planted problems (overlap, duplicates,
date violations) are there so the audit must find them. A sentinel borrower
name is used to prove that borrower values are never written to the output.
"""

import csv
import json
from pathlib import Path

import pytest

from sme_credit.audit import OFFICIAL_7A_COLUMNS, audit_files

SENTINEL_NAME = "SENTINEL_BORROWER_NAME_XYZ"


def _row(**overrides) -> dict:
    base = {c: "" for c in OFFICIAL_7A_COLUMNS}
    base.update(
        AsOfDate="2026-09-30",
        Program=" 7A",
        BorrName=SENTINEL_NAME,
        BorrStreet="1 SIMULATED ST",
        BorrCity="SIMCITY",
        BorrState="CA",
        BorrZip="00000",
        GrossApproval="100000.0",
        ApprovalDate="2015-03-01",
        ApprovalFY="2015",
        FirstDisbursementDate="2015-04-01",
        TermInMonths="120.0",
        NaicsCode="541511",
        BusinessType="CORPORATION",
        BusinessAge="Existing, 5 or more years",
        ProcessingMethod="7a General",
        LoanStatus="P I F",
        PaidInFullDate="2020-01-01",
        ProjectState="CA",
        LocationID="1234",
        RevolverStatus="N",
    )
    base.update(overrides)
    return base


def _write(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=OFFICIAL_7A_COLUMNS, quoting=csv.QUOTE_ALL)
        w.writeheader()
        w.writerows(rows)
    return path


@pytest.fixture()
def synthetic_files(tmp_path: Path):
    clean = _row()
    file_a = _write(
        tmp_path / "a.csv",
        [
            clean,
            dict(clean),  # exact duplicate of `clean` inside file A
            _row(
                ApprovalDate="2015-05-01", FirstDisbursementDate="2015-04-15"
            ),  # disb < approval
            _row(
                LoanStatus="CHGOFF", PaidInFullDate="", ChargeOffDate="2014-01-01"
            ),  # chg < disb
            _row(
                LoanStatus="CHGOFF", PaidInFullDate="", ChargeOffDate=""
            ),  # status, no date
            _row(
                LoanStatus="CANCLD",
                PaidInFullDate="",
                FirstDisbursementDate="",
                ChargeOffDate="2018-01-01",
            ),  # exit date on cancelled loan
            _row(
                LoanStatus="COMMIT",
                PaidInFullDate="",
                FirstDisbursementDate="2016-01-01",
            ),
        ],
    )
    shared = _row(ApprovalDate="2019-10-05", ApprovalFY="2020", LocationID="9999")
    file_b = _write(tmp_path / "b.csv", [shared, _row(ApprovalDate="2019-10-06")])
    file_c = _write(
        tmp_path / "c.csv", [dict(shared)]
    )  # row identical to one in file B
    return [file_a, file_b, file_c]


def test_planted_problems_are_counted(synthetic_files):
    out = audit_files(synthetic_files, chunk_rows=3)
    a = out["files"][0]
    rv = a["rule_violation_counts"]
    assert a["rows"] == 7
    assert a["header_matches_official"] is True
    assert rv["disbursement_before_approval"] == 1
    assert rv["chargeoff_before_disbursement"] == 1
    assert rv["chargeoff_status_without_date"] == 1
    assert rv["exit_date_on_cancelled_exempt_or_undisbursed"] == 1
    assert rv["disbursement_date_on_undisbursed"] == 1
    assert a["exact_duplicate_rows_within_file"] == 1


def test_status_spelling_is_normalised_and_both_counts_kept(synthetic_files):
    a = audit_files(synthetic_files, chunk_rows=10)["files"][0]
    # Three synthetic rows in file A carry the default status 'P I F'.
    assert a["status_raw_counts"].get("P I F") == 3
    assert "PIF" not in a["status_raw_counts"]
    assert a["status_normalised_counts"].get("PIF") == 3


def test_cross_file_identical_rows_are_found(synthetic_files):
    cross = audit_files(synthetic_files, chunk_rows=10)["cross_file"]
    assert cross["pairwise"]["1_vs_2"]["identical_rows_shared"] == 0
    assert cross["pairwise"]["2_vs_3"]["identical_rows_shared"] == 1
    assert cross["exact_duplicate_rows_across_all_files"] == 1


def test_chunk_size_does_not_change_results(synthetic_files):
    small = audit_files(synthetic_files, chunk_rows=2)
    large = audit_files(synthetic_files, chunk_rows=1000)
    # Peak chunk memory is expected to differ with chunk size; everything else must not.
    for result in (small, large):
        for f in result["files"]:
            f.pop("peak_chunk_bytes_in_memory")
    assert small["files"] == large["files"]
    assert small["cross_file"] == large["cross_file"]


def test_borrower_values_never_reach_the_output(synthetic_files):
    out = audit_files(synthetic_files, chunk_rows=10)
    text = json.dumps(out, default=str)
    assert SENTINEL_NAME not in text
    assert "SIMULATED ST" not in text
    assert "SIMCITY" not in text


def test_pii_columns_report_blank_counts_only(synthetic_files):
    a = audit_files(synthetic_files, chunk_rows=10)["files"][0]
    assert a["blank_counts"]["BorrName"] == 0
    assert a["blank_counts"]["FranchiseName"] == 7
    assert "BorrName" not in a["categorical_counts"]


def test_disbursement_lag_histogram(synthetic_files):
    a = audit_files(synthetic_files, chunk_rows=10)["files"][0]
    lag = a["lag_disbursement_minus_approval_days"]
    assert lag["negative"] == 1  # the planted disbursement-before-approval row
    # Non-negative lag rows: records 1, 2 (duplicate), 4, 5, 7 of file A.
    # Record 3 is negative.
    assert sum(lag["histogram"]) == 5
