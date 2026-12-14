"""Tests for duplicate provenance, on SYNTHETIC files only."""

import json
from pathlib import Path

import pandas as pd

from sme_credit.deidentify import deidentify
from sme_credit.duplicates import build
from test_audit import SENTINEL_NAME, _row, _write

SPEC = Path(__file__).resolve().parents[1] / "configs" / "modelling.toml"


def _run(tmp_path: Path, rows: list[dict]):
    raw = _write(tmp_path / "raw.csv", rows)
    deid = tmp_path / "deid.csv.gz"
    deidentify([raw], deid)
    prov = tmp_path / "prov.csv.gz"
    summary = build([raw], deid, prov, tmp_path / "sum.json", SPEC, chunk_rows=2)
    frame = pd.read_csv(prov, dtype=str, keep_default_na=False)
    return frame, summary, prov


def test_classes_are_kept_apart(tmp_path: Path):
    a = _row(LoanStatus="PIF", FirstDisbursementDate="2005-01-01")
    rows = [
        a,
        dict(a),  # exact copy of row 0 in every raw field
        dict(a, BorrName="SENTINEL_OTHER_NAME"),  # differs only in a dropped field
        dict(a, BankName="OTHER BANK"),  # same quasi-key, differs in a kept field
    ]
    frame, _, _ = _run(tmp_path, rows)
    cls = frame["duplicate_class"].tolist()
    assert cls == [
        "",
        "exact_source_duplicate",
        "match_after_identifier_removal",
        "quasi_key_repeat",
    ]


def test_references_point_to_the_first_matching_row(tmp_path: Path):
    a = _row(LoanStatus="PIF", FirstDisbursementDate="2005-01-01")
    frame, _, _ = _run(tmp_path, [a, dict(a), dict(a, BorrName="SENTINEL_X")])
    assert frame.loc[1, "exact_source_duplicate_of"] == "raw.csv#0"
    assert frame.loc[2, "exact_source_duplicate_of"] == ""
    assert frame.loc[2, "retained_match_of"] == "raw.csv#0"


def test_summary_counts_are_reported_separately(tmp_path: Path):
    a = _row(LoanStatus="PIF", FirstDisbursementDate="2005-01-01")
    _, summary, _ = _run(
        tmp_path,
        [a, dict(a), dict(a, BorrName="SENTINEL_X"), dict(a, BankName="OTHER")],
    )
    overall = summary["overall"]
    assert overall["exact_source_duplicates_later_copies"] == 1
    assert overall["match_only_after_identifier_removal_later_copies"] == 1
    assert overall["quasi_key_repeats_later_copies"] == 3
    primary = summary["primary_population"]
    assert primary["exact_source_duplicates_removed"] == 1
    assert primary["match_only_after_removal_rows_kept"] == 1


def test_provenance_has_no_personal_fields(tmp_path: Path):
    a = _row(LoanStatus="PIF", FirstDisbursementDate="2005-01-01")
    _, _, prov = _run(tmp_path, [a, dict(a, BorrName=SENTINEL_NAME)])
    assert SENTINEL_NAME.encode() not in prov.read_bytes()
    header = pd.read_csv(prov, nrows=0).columns.tolist()
    assert header == [
        "source_file",
        "source_row",
        "exact_source_duplicate_of",
        "retained_match_of",
        "quasi_key_repeat_of",
        "duplicate_class",
    ]


def test_summary_is_json_serialisable(tmp_path: Path):
    a = _row(LoanStatus="PIF", FirstDisbursementDate="2005-01-01")
    _, summary, _ = _run(tmp_path, [a])
    json.dumps(summary)
