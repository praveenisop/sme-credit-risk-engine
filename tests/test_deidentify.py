"""Tests for the de-identified working dataset, on SYNTHETIC input files only."""

import gzip
import json
from pathlib import Path

import pandas as pd

from sme_credit.audit import OFFICIAL_7A_COLUMNS
from sme_credit.deidentify import DROP_COLUMNS, deidentify
from test_audit import SENTINEL_NAME, _row, _write


def test_direct_identifiers_are_dropped_and_loan_fields_kept(tmp_path: Path):
    src = _write(tmp_path / "a.csv", [_row(), _row(ApprovalDate="2016-01-01")])
    out = tmp_path / "deid.csv.gz"
    summary = deidentify([src], out)

    with gzip.open(out, "rt", encoding="utf-8") as f:
        df = pd.read_csv(f, dtype=str, keep_default_na=False)
    for col in DROP_COLUMNS:
        assert col not in df.columns
    assert "BorrState" in df.columns
    assert "GrossApproval" in df.columns
    assert summary["rows_in"] == summary["rows_out"] == 2
    assert SENTINEL_NAME not in out.read_bytes().decode("latin-1")


def test_status_and_program_are_normalised_with_sidecar(tmp_path: Path):
    src = _write(tmp_path / "a.csv", [_row(LoanStatus="P I F", Program=" 7A")])
    out = tmp_path / "deid.csv.gz"
    deidentify([src], out)

    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df.loc[0, "LoanStatus"] == "PIF"
    assert df.loc[0, "Program"] == "7A"

    sidecar = json.loads((tmp_path / "deid.summary.json").read_text(encoding="utf-8"))
    assert sidecar["normalisations"]["LoanStatus"].startswith(
        "'P I F' -> 'PIF' (1 rows)"
    )
    assert sidecar["source_row_meaning"].startswith("0-based")


def test_source_row_is_a_position_not_an_identifier(tmp_path: Path):
    a = _write(tmp_path / "a.csv", [_row(), _row(), _row()])
    b = _write(tmp_path / "b.csv", [_row()])
    out = tmp_path / "deid.csv.gz"
    deidentify([a, b], out, chunk_rows=2)

    df = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert df["source_file"].tolist() == ["a.csv"] * 3 + ["b.csv"]
    assert df["source_row"].tolist() == ["0", "1", "2", "0"]
    # The (source_file, source_row) pair is the technical row reference. It must be
    # unique across chunk boundaries and files.
    assert not df.duplicated(["source_file", "source_row"]).any()


def test_business_name_is_dropped(tmp_path: Path):
    src = _write(tmp_path / "a.csv", [_row(FranchiseName="SENTINEL_FRANCHISE_XYZ")])
    out = tmp_path / "deid.csv.gz"
    deidentify([src], out)
    assert "FranchiseName" not in pd.read_csv(out, dtype=str, nrows=1).columns
    assert b"SENTINEL_FRANCHISE_XYZ" not in gzip.open(out).read()


def test_output_columns_are_expected(tmp_path: Path):
    src = _write(tmp_path / "a.csv", [_row()])
    out = tmp_path / "deid.csv.gz"
    summary = deidentify([src], out)
    expected = ["source_file", "source_row"] + [
        c for c in OFFICIAL_7A_COLUMNS if c not in DROP_COLUMNS
    ]
    assert summary["columns_out"] == expected
