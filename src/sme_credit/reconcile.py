"""Row-level reconciliation of every population count. Fits no model.

Each source row receives exactly one status, by the first rule that applies:

1. A label exclusion (sme_credit.labels, spec policy), e.g. excluded_not_exposed,
   excluded_outcome_withheld, excluded_horizon_incomplete.
2. Included by the labels, but ApprovalFY outside every modelling window
   (FY2017 onward, since the windows are FY1991-2016).
3. Included, but a verified exact later copy (provenance: exact_source_duplicate_of).
4. Included, but GrossApproval <= 0 when the spec excludes it.
5. Otherwise kept in the sample, status kept_<window>.

Ambiguous duplicates (match only after identifier removal, quasi-key repeats) never get
a removal status. Tests assert this.

Identities are checked in code against the labels summary, the duplicate summary and
the sample manifest. Any failure raises. The row-level status file holds only technical
references (source_file, source_row) and status codes. No borrower field is read or
written.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

from sme_credit.audit import CHUNK_ROWS
from sme_credit.dataset import load_spec
from sme_credit.labels import label_frame
from sme_credit.sample import _chunks, _gzip_text_writer, policy_from_spec, window_of

LABEL_EXCLUSIONS = [
    "excluded_not_exposed",
    "excluded_unknown_status",
    "excluded_no_start_date",
    "excluded_horizon_incomplete",
    "excluded_outcome_withheld",
    "excluded_chargeoff_no_date",
    "excluded_chargeoff_after_asof",
    "excluded_chargeoff_before_start",
]
STATUS_ORDER = [
    *LABEL_EXCLUSIONS,
    "included_outside_windows",
    "excluded_exact_duplicate",
    "excluded_nonpositive_approval",
    "kept_development",
    "kept_validation",
    "kept_test",
    "kept_stress",
]


def classify_chunk(
    deid: pd.DataFrame,
    prov: pd.DataFrame,
    policy,
    windows: dict,
    exclude_nonpos: bool,
) -> pd.DataFrame:
    """Return one status per row, aligned with deid's index."""
    if not (
        (deid["source_file"].to_numpy() == prov["source_file"].to_numpy()).all()
        and (deid["source_row"].to_numpy() == prov["source_row"].to_numpy()).all()
    ):
        raise RuntimeError("provenance rows do not align with the de-identified rows")
    label = label_frame(deid, policy)["reason"]
    fy = pd.to_numeric(deid["ApprovalFY"].str.strip(), errors="coerce")
    window = pd.Series(
        [window_of(None if pd.isna(v) else int(v), windows) for v in fy],
        index=deid.index,
        dtype=object,
    )
    exact = (prov["exact_source_duplicate_of"].str.strip() != "").to_numpy()
    nonpos = (pd.to_numeric(deid["GrossApproval"]) <= 0).to_numpy()
    included = label.str.startswith("included").to_numpy()
    in_window = window.notna().to_numpy()

    status = label.to_numpy(dtype=object, copy=True)
    status[included & ~in_window] = "included_outside_windows"
    dup = included & in_window & exact
    status[dup] = "excluded_exact_duplicate"
    neg = included & in_window & ~exact & nonpos & exclude_nonpos
    status[neg] = "excluded_nonpositive_approval"
    kept = included & in_window & ~exact & ~(nonpos & exclude_nonpos)
    status[kept] = "kept_" + window.to_numpy(dtype=object)[kept]

    return pd.DataFrame(
        {
            "source_file": deid["source_file"].to_numpy(),
            "source_row": deid["source_row"].to_numpy(),
            "ApprovalFY": fy.to_numpy(),
            "label_reason": label.to_numpy(),
            "exact_later": exact,
            "nonpositive": nonpos,
            "status": status,
        }
    )


def reconcile(
    src: Path,
    provenance: Path,
    spec_path: Path,
    out_dir: Path,
    labels_summary: Path,
    sample_manifest: Path,
    duplicate_summary: Path,
    chunk_rows: int = CHUNK_ROWS,
) -> dict:
    spec = load_spec(spec_path)
    policy = policy_from_spec(spec)
    windows = {k: tuple(v) for k, v in spec["windows"].items()}
    exclude_nonpos = bool(spec["spec"].get("exclude_nonpositive_approval", False))

    out_dir.mkdir(parents=True, exist_ok=True)
    row_path = out_dir / "row_status.csv.gz"
    status_total: Counter = Counter()
    status_by_fy: Counter = Counter()
    exact_total = 0
    nonpos_included = 0
    exact_included = 0
    after_fy: Counter = Counter()
    after_status: Counter = Counter()
    rows = 0
    with _gzip_text_writer(row_path) as fh:
        header = True
        for deid, prov in zip(
            _chunks(src, chunk_rows), _chunks(provenance, chunk_rows), strict=True
        ):
            rows += len(deid)
            res = classify_chunk(deid, prov, policy, windows, exclude_nonpos)
            res.to_csv(fh, index=False, header=header)
            header = False
            status_total.update(res["status"])
            for (f, s), n in Counter(
                zip(res["ApprovalFY"], res["status"], strict=True)
            ).items():
                status_by_fy[(None if pd.isna(f) else int(f), s)] += n
            exact_total += int(res["exact_later"].sum())
            start = pd.to_datetime(
                deid["FirstDisbursementDate"].str.strip(),
                errors="coerce",
                format="%Y-%m-%d",
            )
            asof = pd.to_datetime(
                deid["AsOfDate"].str.strip(), errors="coerce", format="%Y-%m-%d"
            )
            late = (start > asof).to_numpy()
            for f, s in zip(res["ApprovalFY"][late], res["status"][late], strict=True):
                after_fy[str(int(f)) if pd.notna(f) else "missing"] += 1
                after_status[s] += 1
            exact_included += int(
                (
                    res["exact_later"] & res["label_reason"].str.startswith("included")
                ).sum()
            )
            nonpos_included += int(
                (
                    res["nonpositive"] & res["label_reason"].str.startswith("included")
                ).sum()
            )

    unexpected = sorted(set(status_total) - set(STATUS_ORDER))
    if unexpected:
        raise RuntimeError(f"unexpected statuses: {unexpected}")
    counts = {s: int(status_total.get(s, 0)) for s in STATUS_ORDER}

    labels = json.loads(labels_summary.read_text(encoding="utf-8"))["scenarios"]
    primary = labels["primary_5y"]["reasons"]
    manifest = json.loads(sample_manifest.read_text(encoding="utf-8"))
    dup = json.loads(duplicate_summary.read_text(encoding="utf-8"))

    checks: list[dict] = []

    def check(name: str, left, right) -> None:
        checks.append(
            {"check": name, "left": left, "right": right, "passed": left == right}
        )

    check("source_rows_equal_status_total", rows, sum(counts.values()))
    check(
        "labels_included_equal_included_statuses",
        sum(n for r, n in primary.items() if r.startswith("included")),
        sum(counts[s] for s in STATUS_ORDER if s not in LABEL_EXCLUSIONS),
    )
    for r in LABEL_EXCLUSIONS:
        check(f"labels_{r}_equal_status", primary.get(r, 0), counts[r])
    check(
        "exact_later_copies_equal_duplicate_summary",
        exact_total,
        dup["overall"]["exact_source_duplicates_later_copies"],
    )
    check(
        "kept_rows_equal_sample_output_rows",
        sum(counts[s] for s in STATUS_ORDER if s.startswith("kept_")),
        manifest["output_rows"],
    )
    check(
        "exact_removed_from_sample_equal_manifest",
        counts["excluded_exact_duplicate"],
        manifest["exact_source_duplicates_removed_from_sample"],
    )
    check(
        "exact_in_labels_included_all_years_equal_manifest",
        exact_included,
        counts["excluded_exact_duplicate"]
        + manifest["exact_source_duplicates_outside_windows"],
    )
    check(
        "nonpositive_included_equal_manifest",
        nonpos_included,
        manifest["nonpositive_gross_approval_in_primary"],
    )

    failed = [c for c in checks if not c["passed"]]
    result = {
        "source_rows": rows,
        "source_exact_later_copies": exact_total,
        "source_nonpositive_gross_approval_included": nonpos_included,
        "status_counts": counts,
        "status_by_approval_fy": {
            str(f): {s: n for (ff, s), n in status_by_fy.items() if ff == f}
            for f in sorted({ff for ff, _ in status_by_fy if ff is not None})
        },
        "disbursed_after_asof": {
            "rows": int(sum(after_fy.values())),
            "by_fy": dict(sorted(after_fy.items())),
            "by_status": dict(sorted(after_status.items())),
        },
        "checks": checks,
        "all_checks_passed": not failed,
        "row_status_file": row_path.name,
    }
    (out_dir / "reconciliation.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    if failed:
        raise RuntimeError(f"reconciliation failed: {failed}")
    return result


def main() -> int:
    from sme_credit.config import load_config

    cfg = load_config()
    interim = cfg.paths.interim_data
    processed = cfg.paths.processed_data
    result = reconcile(
        src=interim / "sba_7a_deidentified.csv.gz",
        provenance=interim / "duplicates" / "provenance.csv.gz",
        spec_path=cfg.paths.root / "configs" / "modelling.toml",
        out_dir=interim / "reconciliation",
        labels_summary=interim / "labels_summary.json",
        sample_manifest=processed / "sba_7a_modelling_sample.manifest.json",
        duplicate_summary=interim / "duplicates" / "duplicate_summary.json",
    )
    print(
        json.dumps(
            {
                "all_checks_passed": result["all_checks_passed"],
                "status_counts": result["status_counts"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
