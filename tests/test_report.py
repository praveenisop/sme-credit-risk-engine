"""Tests for Phase 1 report generation. SYNTHETIC data only, aggregate outputs."""

from pathlib import Path

from sme_credit.dataset import load_spec
from sme_credit.report import (
    write_cohort_report,
    write_exclusion_report,
    write_missingness_report,
    write_target_specification,
    write_temporal_report,
)
from test_reconcile import SPEC, pipeline  # noqa: F401  (pytest fixture)

SENTINEL = "SYNTHETIC OTHER NAME"


def _outputs(pipeline, tmp_path: Path) -> dict[str, Path]:  # noqa: F811
    spec = load_spec(SPEC)
    manifest = pipeline["manifest"]
    rec = pipeline["result"]
    out = {
        "target": tmp_path / "target.md",
        "exclusion": tmp_path / "exclusion.md",
        "missing": tmp_path / "missing.md",
        "cohort": tmp_path / "cohort.md",
        "temporal": tmp_path / "temporal.md",
    }
    write_target_specification(spec, manifest, out["target"])
    write_exclusion_report(rec, manifest, out["exclusion"])
    write_missingness_report(manifest, out["missing"])
    write_cohort_report(manifest, pipeline["sample_csv"], out["cohort"])
    write_temporal_report(spec, manifest, out["temporal"])
    return out


def test_all_reports_are_generated(pipeline, tmp_path):  # noqa: F811
    outs = _outputs(pipeline, tmp_path)
    for path in outs.values():
        assert path.exists() and path.stat().st_size > 0


def test_exclusion_report_states_reconciliation_result(pipeline, tmp_path):  # noqa: F811
    text = _outputs(pipeline, tmp_path)["exclusion"].read_text(encoding="utf-8")
    assert "All checks passed: **True**" in text
    assert "Source rows: 11." in text


def test_exclusion_report_separates_duplicate_populations(pipeline, tmp_path):  # noqa: F811
    text = _outputs(pipeline, tmp_path)["exclusion"].read_text(encoding="utf-8")
    m = pipeline["manifest"]
    assert f"| {m['exact_source_duplicates_removed_from_sample']} |" in text
    assert f"| {m['exact_source_duplicates_outside_windows']:,} |" in text


def test_cohort_report_rows_match_sample(pipeline, tmp_path):  # noqa: F811
    import pandas as pd

    text = _outputs(pipeline, tmp_path)["cohort"].read_text(encoding="utf-8")
    df = pd.read_csv(pipeline["sample_csv"], dtype=str, keep_default_na=False)
    for fy, n in df["ApprovalFY"].value_counts().items():
        assert f"| {fy} |" in text
        assert f"{n:,}" in text


def test_reports_contain_no_borrower_identifiers(pipeline, tmp_path):  # noqa: F811
    outs = _outputs(pipeline, tmp_path)
    for path in outs.values():
        text = path.read_text(encoding="utf-8")
        assert SENTINEL not in text
        assert "SIMULATED ST" not in text


def test_target_report_names_observed_proxy_and_limits(pipeline, tmp_path):  # noqa: F811
    text = _outputs(pipeline, tmp_path)["target"].read_text(encoding="utf-8")
    assert "observed proxy" in text
    assert "not an IFRS 9" in text
    assert "iwoca" in text  # generalisation limit stated
