"""Integrity, schema, privacy and temporal gates for the frozen modelling sample.

Each gate is a named check with the evidence behind it. A required gate that fails
makes the command exit non-zero. An informational gate is reported but does not block,
for example the stress window, which is descriptive by decision.

Run: uv run --locked python -m sme_credit.validate
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import pandas as pd

from sme_credit.dataset import (
    CATEGORICAL_FEATURES,
    COHORT,
    FORBIDDEN_IN_SAMPLE,
    NUMERIC_FEATURES,
    REFERENCE_COLUMNS,
    TARGET,
    WINDOW,
    WINDOW_ORDER,
    load_sample,
    load_spec,
    split_masks,
    window_for_year,
    windows_from_spec,
)


@dataclass
class Gate:
    id: str
    name: str
    passed: bool
    required: bool
    detail: dict = field(default_factory=dict)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def run_gates(
    sample_path: Path,
    manifest_path: Path,
    spec_path: Path,
    provenance_path: Path,
) -> list[Gate]:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    spec = load_spec(spec_path)
    windows = windows_from_spec(spec)
    gates: list[Gate] = []
    try:
        df = load_sample(sample_path)
    except ValueError as exc:
        # The strict typed load failed (for example a blank numeric value). Record it
        # as a failed gate instead of crashing. Later gates need typed data, so they
        # are not evaluated.
        gates.append(
            Gate(
                "G11",
                "numeric features and typed columns parse",
                False,
                True,
                {"error": str(exc), "later_gates": "not evaluated"},
            )
        )
        return gates

    def gate(id_: str, name: str, ok: bool, required: bool = True, **detail) -> None:
        gates.append(Gate(id_, name, bool(ok), required, detail))

    # G01-G03: the files are the ones the manifest describes.
    digest = _sha256(sample_path)
    gate(
        "G01",
        "sample hash matches manifest",
        digest == manifest["output_sha256"],
        actual=digest,
        expected=manifest["output_sha256"],
    )
    gate(
        "G02",
        "row count matches manifest",
        len(df) == manifest["output_rows"],
        actual=len(df),
        expected=manifest["output_rows"],
    )
    spec_hash = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    gate(
        "G03",
        "specification hash matches manifest",
        spec_hash == manifest["spec_sha256"],
        actual=spec_hash,
        expected=manifest["spec_sha256"],
    )

    # G04-G05: schema and forbidden fields.
    columns = list(pd.read_csv(sample_path, nrows=0).columns)
    gate(
        "G04",
        "columns match the manifest",
        columns == manifest["columns"],
        actual=columns,
        expected=manifest["columns"],
    )
    present = sorted(set(columns) & FORBIDDEN_IN_SAMPLE)
    gate(
        "G05",
        "no outcome, post-approval, lender, personal or unverified field",
        not present,
        forbidden_present=present,
    )

    # G06-G07: target and row keys.
    y_ok = df[TARGET].isin([0, 1]).all()
    gate(
        "G06",
        "target is 0 or 1 with no missing values",
        y_ok,
        values=sorted(df[TARGET].unique().tolist()),
    )
    refs_ok = (df["source_file"] != "").all() and df["source_row"].ge(0).all()
    gate("G07", "source references present and non-negative", refs_ok)
    key_unique = not df.duplicated(list(REFERENCE_COLUMNS)).any()
    gate("G08", "(source_file, source_row) unique in the sample", key_unique)

    # G09-G10: temporal windows and cohorts.
    expected_window = df[COHORT].map(lambda fy: window_for_year(int(fy), windows))
    mismatch = int((expected_window.astype(str) != df[WINDOW].astype(str)).sum())
    gate(
        "G09",
        "window agrees with ApprovalFY for every row",
        mismatch == 0,
        mismatches=mismatch,
    )
    per_year = df.groupby(COHORT, observed=True)[WINDOW].nunique()
    gate(
        "G10",
        "each approval year lies in exactly one window",
        bool((per_year == 1).all()),
        years=int(len(per_year)),
    )

    # G11-G13: features.
    numeric_ok = {}
    for col in NUMERIC_FEATURES:
        numeric_ok[col] = int(df[col].isna().sum())
    gate(
        "G11",
        "numeric features parse with no missing values",
        all(v == 0 for v in numeric_ok.values()),
        missing=numeric_ok,
    )
    nonpos = int((df["GrossApproval"] <= 0).sum())
    gate("G12", "gross approval is positive", nonpos == 0, non_positive=nonpos)
    blanks = {
        c: int((df[c].astype(str).str.strip() == "").sum())
        for c in CATEGORICAL_FEATURES
    }
    gate(
        "G13",
        "categorical features have no blank values (explicit levels only)",
        all(v == 0 for v in blanks.values()),
        blanks=blanks,
    )
    franchise_levels = sorted(df["FranchiseStatus"].astype(str).unique().tolist())
    naics_bad = sorted(
        v
        for v in df["NaicsSector"].astype(str).unique()
        if v != "unknown" and not (len(v) == 2 and v.isdigit())
    )
    gate(
        "G14",
        "FranchiseStatus and NaicsSector have valid levels",
        set(franchise_levels) <= {"coded", "unknown"} and not naics_bad,
        franchise_levels=franchise_levels,
        invalid_naics=naics_bad,
    )

    # G15-G16: provenance. The sample must trace back to the duplicate provenance.
    prov = pd.read_csv(
        provenance_path,
        dtype=str,
        keep_default_na=False,
        usecols=["source_file", "source_row", "exact_source_duplicate_of"],
    )
    sample_keys = df["source_file"] + "#" + df["source_row"].astype(str)
    prov_keys = prov["source_file"] + "#" + prov["source_row"]
    in_prov = sample_keys.isin(set(prov_keys))
    gate(
        "G15",
        "every sample row traces to the provenance file",
        bool(in_prov.all()),
        untraced=int((~in_prov).sum()),
    )
    later = set(
        (
            prov.loc[prov["exact_source_duplicate_of"] != "", "source_file"]
            + "#"
            + prov.loc[prov["exact_source_duplicate_of"] != "", "source_row"]
        ).tolist()
    )
    n_later = int(sample_keys.isin(later).sum())
    gate(
        "G16",
        "no exact source duplicate (later copy) remains in the sample",
        n_later == 0,
        exact_duplicates_in_sample=n_later,
    )

    # G17-G18: maturity.
    horizon = manifest["cohort_horizon_check"]
    late = [fy for fy, v in horizon.items() if not v["on_or_before_cutoff"]]
    gate(
        "G17",
        "every cohort's latest horizon end is on or before the cut-off",
        not late and manifest["horizon_violations_in_sample"] == 0,
        cohorts=len(horizon),
        late_cohorts=late,
        row_violations=manifest["horizon_violations_in_sample"],
    )
    verdicts = manifest["maturity_verdict_by_window"]
    for name, id_, required in [
        ("development", "G18", True),
        ("validation", "G19", True),
        ("test", "G20", True),
        ("stress", "G21", False),
    ]:
        v = verdicts[name]
        gate(
            id_,
            f"{name} window meets the maturity limits",
            v["passes"],
            required=required,
            censored=v["censored_share_of_disbursed"],
            withheld=v["withheld_share_of_resolved"],
        )

    # G22-G23: temporal order and class presence.
    masks = split_masks(df, windows)
    years = {
        name: sorted(df.loc[masks[name], COHORT].unique().tolist())
        for name in WINDOW_ORDER
    }
    # An empty window cannot be ordered, so it fails the gate rather than raising.
    nonempty = all(years[w] for w in ("development", "validation", "test"))
    ordered = nonempty and (
        max(years["development"]) < min(years["validation"])
        and max(years["validation"]) < min(years["test"])
    )
    gate(
        "G22",
        "windows are in time order with no shared approval year",
        ordered,
        years_present={w: len(years[w]) for w in WINDOW_ORDER},
    )
    classes = {
        name: {
            int(k): int(v)
            for k, v in df.loc[masks[name], TARGET].value_counts().items()
        }
        for name in WINDOW_ORDER
        if masks[name].any()
    }
    both = all(len(c) == 2 for c in classes.values())
    gate("G23", "every window contains both outcome classes", both, classes=classes)

    return gates


def write_report(gates: list[Gate], out_json: Path, out_md: Path) -> bool:
    required_ok = all(g.passed for g in gates if g.required)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {"all_required_passed": required_ok, "gates": [asdict(g) for g in gates]},
            indent=2,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Phase 1 validation gates",
        "",
        f"Required gates all passed: **{'yes' if required_ok else 'NO'}**.",
        "",
        "| Gate | Check | Required | Result |",
        "|---|---|---|---|",
    ]
    for g in gates:
        result = (
            "PASS"
            if g.passed
            else ("FAIL" if g.required else "NOT MET (informational)")
        )
        lines.append(
            f"| {g.id} | {g.name} | {'yes' if g.required else 'no'} | {result} |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return required_ok


def main() -> int:
    from sme_credit.config import load_config

    cfg = load_config()
    processed = cfg.paths.processed_data
    gates = run_gates(
        processed / "sba_7a_modelling_sample.csv.gz",
        processed / "sba_7a_modelling_sample.manifest.json",
        cfg.paths.root / "configs" / "modelling.toml",
        cfg.paths.interim_data / "duplicates" / "provenance.csv.gz",
    )
    reports = cfg.paths.root / "reports" / "phase1"
    ok = write_report(
        gates, reports / "validation_gates.json", reports / "validation_gates.md"
    )
    for g in gates:
        status = "PASS" if g.passed else ("FAIL" if g.required else "NOT MET (info)")
        print(f"{g.id} {status} {g.name}")
    print("required gates passed:", ok)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
