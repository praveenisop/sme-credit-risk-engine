"""Regression tests for population reconciliation. SYNTHETIC data only."""

import json
from pathlib import Path

import pytest

from sme_credit.deidentify import deidentify
from sme_credit.duplicates import build as build_provenance
from sme_credit.labels import summarise
from sme_credit.reconcile import reconcile
from sme_credit.sample import build
from test_audit import _row, _write


def _r(**kw) -> dict:
    base = {
        "GrossApproval": "1000",
        "SBAGuaranteedApproval": "500",
        "TermInMonths": "60",
    }
    base.update(kw)
    return _row(**base)


SPEC = Path(__file__).resolve().parents[1] / "configs" / "modelling.toml"


@pytest.fixture()
def pipeline(tmp_path: Path):
    rows = [
        # FY2000 PIF, exact duplicated (later copy removed from the sample)
        _r(ApprovalFY="2000", LoanStatus="PIF", FirstDisbursementDate="2005-01-01"),
        _r(ApprovalFY="2000", LoanStatus="PIF", FirstDisbursementDate="2005-01-01"),
        # Same retained fields, different identifier only: AMBIGUOUS, must be kept
        _r(
            ApprovalFY="2000",
            LoanStatus="PIF",
            FirstDisbursementDate="2005-01-01",
            BorrName="SYNTHETIC OTHER NAME",
        ),
        # Non-positive approval inside a window: excluded by spec
        _r(
            ApprovalFY="2001",
            LoanStatus="PIF",
            FirstDisbursementDate="2006-01-01",
            GrossApproval="-100",
        ),
        # FY2019 PIF twice: outside every window, one exact later copy
        _r(ApprovalFY="2019", LoanStatus="PIF", FirstDisbursementDate="2019-01-01"),
        _r(ApprovalFY="2019", LoanStatus="PIF", FirstDisbursementDate="2019-01-01"),
        # Charged off, horizon incomplete: label exclusion, kept out of the sample
        _r(
            ApprovalFY="2021",
            LoanStatus="PIF",
            FirstDisbursementDate="2021-10-01",
        ),
        # Withheld outcome: label exclusion
        _r(ApprovalFY="2013", LoanStatus="EXEMPT", FirstDisbursementDate="2014-01-01"),
        # Disbursement dated after AsOfDate: cannot have a complete horizon
        _r(ApprovalFY="2019", LoanStatus="PIF", FirstDisbursementDate="2030-01-01"),
        # Ordinary kept row, test window
        _r(ApprovalFY="2013", LoanStatus="PIF", FirstDisbursementDate="2014-01-01"),
        # Ordinary kept row, development window, charged off within horizon
        _r(
            ApprovalFY="2003",
            LoanStatus="CHGOFF",
            FirstDisbursementDate="2004-01-01",
            ChargeOffDate="2006-01-01",
        ),
    ]
    raw = _write(tmp_path / "raw.csv", rows)
    deid = tmp_path / "deid.csv.gz"
    deidentify([raw], deid)
    prov = tmp_path / "provenance.csv.gz"
    dup_json = tmp_path / "duplicate_summary.json"
    build_provenance([raw], deid, prov, dup_json, SPEC, chunk_rows=3)
    out = tmp_path / "sample.csv.gz"
    manifest = tmp_path / "sample.manifest.json"
    build(deid, prov, out, manifest, SPEC, chunk_rows=3)
    labels = tmp_path / "labels_summary.json"
    labels.write_text(
        json.dumps(summarise(deid, chunk_rows=3), indent=2), encoding="utf-8"
    )
    result = reconcile(
        src=deid,
        provenance=prov,
        spec_path=SPEC,
        out_dir=tmp_path / "reconciliation",
        labels_summary=labels,
        sample_manifest=manifest,
        duplicate_summary=dup_json,
        chunk_rows=3,
    )
    return {
        "result": result,
        "manifest": json.loads(manifest.read_text(encoding="utf-8")),
        "dir": tmp_path / "reconciliation",
        "deid": deid,
        "prov": prov,
        "manifest_path": manifest,
        "sample_csv": tmp_path / "sample.csv.gz",
        "provenance": prov,
        "dup_json": dup_json,
    }


def test_all_population_checks_reconcile(pipeline):
    result = pipeline["result"]
    assert result["all_checks_passed"] is True
    assert all(c["passed"] for c in result["checks"])
    assert result["source_rows"] == sum(result["status_counts"].values())


def test_every_source_row_has_exactly_one_status(pipeline):
    result = pipeline["result"]
    assert result["source_rows"] == 11
    assert sum(result["status_counts"].values()) == 11


def test_disbursement_after_cutoff_is_measured_and_excluded(pipeline):
    late = pipeline["result"]["disbursed_after_asof"]
    assert late["rows"] == 1
    assert late["by_fy"] == {"2019": 1}
    assert late["by_status"] == {"excluded_horizon_incomplete": 1}


def test_exact_copy_inside_window_is_removed_and_counted(pipeline):
    counts = pipeline["result"]["status_counts"]
    assert counts["excluded_exact_duplicate"] == 1
    assert pipeline["manifest"]["exact_source_duplicates_removed_from_sample"] == 1


def test_exact_copy_outside_window_is_not_removed_as_sample_r(pipeline):
    m = pipeline["manifest"]
    # the FY2019 later copy is labels-included but outside every window
    assert m["exact_source_duplicates_outside_windows"] == 1
    # both FY2019 rows are labels-included and outside the windows
    assert pipeline["result"]["status_counts"]["included_outside_windows"] == 2


def test_ambiguous_identifier_only_match_is_preserved(pipeline):
    rows = _read_status(pipeline["dir"] / "row_status.csv.gz")
    prov = _read_prov(pipeline["prov"])
    ambiguous = [
        r
        for r, p in zip(rows, prov, strict=True)
        if p["duplicate_class"] == "match_after_identifier_removal"
    ]
    assert ambiguous, "fixture must contain an identifier-only match"
    assert all(r["status"] != "excluded_exact_duplicate" for r in ambiguous)
    assert all(r["status"].startswith("kept_") for r in ambiguous)


def test_nonpositive_approval_excluded_with_its_own_status(pipeline):
    counts = pipeline["result"]["status_counts"]
    assert counts["excluded_nonpositive_approval"] == 1
    assert pipeline["manifest"]["nonpositive_gross_approval_in_primary"] == 1


def test_label_exclusions_match_labels_summary(pipeline):
    counts = pipeline["result"]["status_counts"]
    assert counts["excluded_outcome_withheld"] == 1
    # the fixture has one short-horizon loan and one disbursed after AsOfDate
    assert counts["excluded_horizon_incomplete"] == 2


def test_sample_rows_equal_kept_statuses(pipeline):
    counts = pipeline["result"]["status_counts"]
    kept = sum(v for k, v in counts.items() if k.startswith("kept_"))
    assert kept == pipeline["manifest"]["output_rows"]


def test_status_file_holds_no_borrower_fields(pipeline):
    text = _gunzip(pipeline["dir"] / "row_status.csv.gz")
    header = text.splitlines()[0].split(",")
    assert header == [
        "source_file",
        "source_row",
        "ApprovalFY",
        "label_reason",
        "exact_later",
        "nonpositive",
        "status",
    ]
    assert "SYNTHETIC OTHER NAME" not in text
    assert "BorrName" not in text


def test_a_broken_identity_raises(pipeline, tmp_path):
    labels = tmp_path / "labels_bad.json"
    data = json.loads(json.dumps(summarise(pipeline["deid"], chunk_rows=3), indent=2))
    data["scenarios"]["primary_5y"]["reasons"]["excluded_outcome_withheld"] += 1
    labels.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match="reconciliation failed"):
        reconcile(
            src=pipeline["deid"],
            provenance=pipeline["prov"],
            spec_path=SPEC,
            out_dir=tmp_path / "bad",
            labels_summary=labels,
            sample_manifest=pipeline["manifest_path"],
            duplicate_summary=pipeline["dup_json"],
            chunk_rows=3,
        )


def _gunzip(path: Path) -> str:
    import gzip

    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return fh.read()


def _read_status(path: Path) -> list[dict]:
    import csv
    import gzip

    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _read_prov(path: Path) -> list[dict]:
    import csv
    import gzip

    with gzip.open(path, "rt", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))
