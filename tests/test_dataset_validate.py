"""Tests for the typed sample loader, split masks and validation gates."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_credit.dataset import load_sample, split_masks
from sme_credit.validate import run_gates
from test_reconcile import SPEC, pipeline  # noqa: F401  (pytest fixture)

WINDOWS = {
    "development": (1991, 2008),
    "validation": (2009, 2011),
    "test": (2012, 2014),
    "stress": (2015, 2016),
}


def _tiny_sample(path: Path, fys: list[int], windows: list[str]) -> None:
    rows = []
    for i, (fy, w) in enumerate(zip(fys, windows, strict=True)):
        rows.append(
            {
                "source_file": "synthetic.csv",
                "source_row": str(i),
                "ApprovalFY": str(fy),
                "window": w,
                "y": "1" if i % 2 else "0",
                "GrossApproval": "1000",
                "SBAGuaranteedApproval": "500",
                "TermInMonths": "60",
                "RevolverStatus": "0",
                "ProcessingMethod": "PN",
                "NaicsSector": "11",
                "BorrState": "CA",
                "ProjectState": "CA",
                "BusinessType": "CORPORATION",
                "BusinessAge": "unknown",
                "FranchiseStatus": "unknown",
                "CollateralInd": "Y",
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def test_load_sample_applies_strict_types(tmp_path: Path):
    path = tmp_path / "s.csv"
    _tiny_sample(path, [2000, 2012], ["development", "test"])
    df = load_sample(path)
    assert df["source_row"].dtype == np.int64
    assert df["ApprovalFY"].dtype == np.int16
    assert df["y"].dtype == np.int8
    assert df["GrossApproval"].dtype == np.float64
    assert str(df["window"].dtype) == "category"
    assert str(df["BusinessType"].dtype) == "category"


def test_split_masks_partition_every_row(tmp_path: Path):
    path = tmp_path / "s.csv"
    _tiny_sample(
        path, [1995, 2009, 2013, 2016], ["development", "validation", "test", "stress"]
    )
    df = load_sample(path)
    masks = split_masks(df, WINDOWS)
    stacked = np.vstack([masks[w] for w in WINDOWS])
    assert (stacked.sum(axis=0) == 1).all()  # disjoint and exhaustive
    assert masks["validation"].sum() == 1


def test_split_masks_raise_when_window_disagrees_with_year(tmp_path: Path):
    path = tmp_path / "s.csv"
    _tiny_sample(path, [2009], ["development"])  # 2009 belongs to validation
    df = load_sample(path)
    with pytest.raises(ValueError, match="disagrees"):
        split_masks(df, WINDOWS)


def test_untampered_sample_passes_structural_gates(pipeline):  # noqa: F811
    gates = run_gates(
        pipeline["sample_csv"],
        pipeline["manifest_path"],
        SPEC,
        pipeline["prov"],
    )
    by_id = {g.id: g for g in gates}
    assert by_id["G01"].passed  # hash matches manifest
    assert by_id["G02"].passed  # row count matches manifest
    assert by_id["G05"].passed  # no forbidden field


def test_added_forbidden_column_fails_forbidden_gate(pipeline, tmp_path):  # noqa: F811
    df = pd.read_csv(pipeline["sample_csv"], dtype=str, keep_default_na=False)
    df["BorrState_copy_of_outcome"] = "x"
    df["LoanStatus"] = "PIF"  # post-approval outcome field
    tampered = tmp_path / "tampered.csv.gz"
    df.to_csv(tampered, index=False)
    gates = run_gates(tampered, pipeline["manifest_path"], SPEC, pipeline["prov"])
    by_id = {g.id: g for g in gates}
    assert not by_id["G05"].passed
    assert "LoanStatus" in by_id["G05"].detail["forbidden_present"]


def test_target_outside_zero_one_fails_target_gate(pipeline, tmp_path):  # noqa: F811
    df = pd.read_csv(pipeline["sample_csv"], dtype=str, keep_default_na=False)
    df.loc[0, "y"] = "2"
    tampered = tmp_path / "tampered.csv.gz"
    df.to_csv(tampered, index=False)
    gates = run_gates(tampered, pipeline["manifest_path"], SPEC, pipeline["prov"])
    by_id = {g.id: g for g in gates}
    assert not by_id["G06"].passed


def test_sample_hash_is_checked(pipeline, tmp_path):  # noqa: F811
    df = pd.read_csv(pipeline["sample_csv"], dtype=str, keep_default_na=False)
    df.loc[0, "GrossApproval"] = "999999"
    tampered = tmp_path / "tampered.csv.gz"
    df.to_csv(tampered, index=False)
    gates = run_gates(tampered, pipeline["manifest_path"], SPEC, pipeline["prov"])
    assert not {g.id: g for g in gates}["G01"].passed
