"""Tests for the modelling sample builder, on SYNTHETIC files only (no model fitted)."""

import gzip
import json
from pathlib import Path

import pandas as pd
import pytest

from sme_credit.deidentify import deidentify
from sme_credit.duplicates import build as build_provenance
from sme_credit.sample import build, load_spec, wilson, window_of
from test_audit import SENTINEL_NAME, _row, _write

SPEC = Path(__file__).resolve().parents[1] / "configs" / "modelling.toml"
WINDOWS = {
    "development": (1991, 2008),
    "validation": (2009, 2011),
    "test": (2012, 2014),
    "stress": (2015, 2016),
}


@pytest.fixture()
def built(tmp_path: Path):
    rows = [
        _row(ApprovalFY="2000", LoanStatus="PIF", FirstDisbursementDate="2005-01-01"),
        _row(  # exact copy of the first row in every raw field: removed
            ApprovalFY="2000", LoanStatus="PIF", FirstDisbursementDate="2005-01-01"
        ),
        _row(
            ApprovalFY="2000",
            LoanStatus="CHGOFF",
            FirstDisbursementDate="2005-01-01",
            ChargeOffDate="2007-01-01",
            NaicsCode="",
            FranchiseCode="",
        ),
        _row(
            ApprovalFY="2013", LoanStatus="EXEMPT", FirstDisbursementDate="2014-01-01"
        ),
        _row(ApprovalFY="2019", LoanStatus="PIF", FirstDisbursementDate="2019-01-01"),
        _row(
            ApprovalFY="2013",
            LoanStatus="PIF",
            FirstDisbursementDate="2014-01-01",
            FranchiseCode="F123",
        ),
        _row(ApprovalFY="2010", LoanStatus="PIF", FirstDisbursementDate="2011-01-01"),
        _row(  # disbursed too late for a complete five-year window
            ApprovalFY="2021", LoanStatus="PIF", FirstDisbursementDate="2021-10-01"
        ),
    ]
    raw = _write(tmp_path / "raw.csv", rows)
    deid = tmp_path / "deid.csv.gz"
    deidentify([raw], deid)
    prov = tmp_path / "provenance.csv.gz"
    build_provenance([raw], deid, prov, tmp_path / "dup.json", SPEC, chunk_rows=3)
    out = tmp_path / "sample.csv.gz"
    manifest = tmp_path / "sample.manifest.json"
    result = build(deid, prov, out, manifest, SPEC, chunk_rows=3)
    return out, manifest, result


def test_rows_fall_in_the_expected_windows(built):
    out, _, _ = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert sorted(df["window"].unique()) == ["development", "test", "validation"]
    assert df.loc[df["ApprovalFY"] == "2000", "window"].unique().tolist() == [
        "development"
    ]


def test_outside_windows_and_withheld_rows_are_not_written(built):
    out, _, _ = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert "2019" not in set(df["ApprovalFY"])  # after the approved windows
    assert "2021" not in set(df["ApprovalFY"])  # horizon not complete
    # The EXEMPT row (FY2013) is excluded. The test window keeps only the PIF row.
    assert (df["ApprovalFY"] == "2013").sum() == 1


def test_only_verified_exact_duplicates_are_removed(built):
    out, _, result = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert (df["ApprovalFY"] == "2000").sum() == 2  # one PIF, one CHGOFF
    assert result["exact_source_duplicates_removed_from_primary"] == 1


def test_labels_are_correct(built):
    out, _, _ = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    # FY2000 development: one repaid loan (0) and one charged-off loan (1).
    dev = df[df["window"] == "development"].sort_values("y")["y"].tolist()
    assert dev == ["0", "1"]
    # FY2013 test: the repaid loan is 0. The EXEMPT loan never reaches the sample.
    assert df.loc[df["window"] == "test", "y"].tolist() == ["0"]


def test_franchise_and_naics_unknown_are_explicit_levels(built):
    out, _, _ = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert "FranchiseCode" not in df.columns
    assert set(df["FranchiseStatus"]) == {"coded", "unknown"}
    assert "unknown" in set(df["NaicsSector"])  # the blank NAICS row
    assert "" not in set(df["FranchiseStatus"])


def test_sample_has_no_borrower_fields_and_no_sentinel_name(built):
    out, _, _ = built
    df = pd.read_csv(out, dtype=str, keep_default_na=False, nrows=1)
    for col in ["BorrName", "BorrStreet", "BorrCity", "BorrZip", "FranchiseName"]:
        assert col not in df.columns
    assert SENTINEL_NAME.encode() not in gzip.open(out).read()


def test_build_is_reproducible_and_chunk_size_invariant(built):
    _, manifest, result = built
    deid = manifest.parent / "deid.csv.gz"
    prov = manifest.parent / "provenance.csv.gz"
    again = build(
        deid,
        prov,
        manifest.parent / "again.csv.gz",
        manifest.parent / "again.manifest.json",
        SPEC,
        chunk_rows=2,  # different chunking, same content
    )
    assert again["output_sha256"] == result["output_sha256"]
    assert again["spec_sha256"] == result["spec_sha256"]


def test_manifest_records_provenance_horizon_and_intervals(built):
    _, manifest, result = built
    data = json.loads(manifest.read_text(encoding="utf-8"))
    assert data["spec_sha256"] == result["spec_sha256"]
    assert data["provenance_sha256"]
    checks = data["cohort_horizon_check"]
    assert checks and all(v["on_or_before_cutoff"] for v in checks.values())
    assert data["horizon_violations_in_sample"] == 0
    fy = data["maturity_by_approval_fy"]
    assert fy["2000"]["horizon_incomplete_rows"] == 0
    assert fy["2021"]["horizon_incomplete_rows"] == 1  # disbursed after the cut-off
    verdicts = data["maturity_verdict_by_window"]
    assert set(verdicts) == {"development", "validation", "test", "stress"}
    assert verdicts["development"]["passes"] is True
    assert data["by_window"]["development"]["wilson95"] is not None


def test_baseline_features_exclude_leakage_and_lender_fields():
    spec = load_spec(SPEC)
    banned = {
        "LoanStatus",
        "ChargeOffDate",
        "PaidInFullDate",
        "GrossChargeOffAmount",
        "JobsSupported",
        "SoldSecMrktInd",
        "FirstDisbursementDate",
        "LocationID",
        "AsOfDate",
        "InitialInterestRate",
        "FixedorVariableInterestInd",
        "FranchiseCode",
    }
    banned |= {c for c in spec["features"]["baseline"] if c.startswith("Bank")}
    assert not banned & set(spec["features"]["baseline"])


def test_window_boundaries_are_inclusive_and_disjoint():
    assert window_of(1991, WINDOWS) == "development"
    assert window_of(2008, WINDOWS) == "development"
    assert window_of(2009, WINDOWS) == "validation"
    assert window_of(2014, WINDOWS) == "test"
    assert window_of(2015, WINDOWS) == "stress"
    assert window_of(2017, WINDOWS) is None
    assert window_of(None, WINDOWS) is None


def test_wilson_interval_matches_known_value():
    lo, hi = wilson(5, 10)
    assert round(lo, 4) == 0.2366
    assert round(hi, 4) == 0.7634
