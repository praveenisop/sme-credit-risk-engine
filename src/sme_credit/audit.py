"""Chunked audit of the SBA 7(a) CSV files.

Design notes:
- Files are read in chunks of CHUNK_ROWS rows. Nothing loads a whole file.
- Every field is read as text (dtype=str). Types are inferred by explicit parsing,
  so that malformed values are counted instead of silently converted.
- Only aggregates are kept: counts, histograms and 64-bit row hashes. Borrower
  fields (PII_COLUMNS) get blank counts only. Their values are never counted,
  printed or stored.
- Row hashes come from pandas' vectorised hash_pandas_object (64-bit). For about
  2 million rows the chance of any collision is roughly 1e-7, so duplicate
  counts are reliable to that accuracy. Hashes are not identifiers.
- estimate_memory() measures one chunk before the audit runs, so the memory
  need is known before the full pass.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CHUNK_ROWS = 100_000
MAX_DAYS = 10_000  # histogram range for day-valued durations

OFFICIAL_7A_COLUMNS = [
    "AsOfDate", "Program", "LocationID", "BorrName", "BorrStreet", "BorrCity",
    "BorrState", "BorrZip", "BankName", "BankFDICNumber", "BankNCUANumber",
    "BankStreet", "BankCity", "BankState", "BankZip", "GrossApproval",
    "SBAGuaranteedApproval", "ApprovalDate", "ApprovalFY", "FirstDisbursementDate",
    "ProcessingMethod", "InitialInterestRate", "FixedorVariableInterestInd",
    "TermInMonths", "NaicsCode", "NaicsDescription", "FranchiseCode", "FranchiseName",
    "ProjectCounty", "ProjectState", "SBADistrictOffice", "CongressionalDistrict",
    "BusinessType", "BusinessAge", "LoanStatus", "PaidInFullDate", "ChargeOffDate",
    "GrossChargeOffAmount", "RevolverStatus", "JobsSupported", "CollateralInd",
    "SoldSecMrktInd",
]  # fmt: skip

# Direct and quasi identifiers of borrowers. Blank counts only; never values.
PII_COLUMNS = ["BorrName", "BorrStreet", "BorrCity", "BorrZip", "FranchiseName"]

DATE_COLUMNS = [
    "AsOfDate",
    "ApprovalDate",
    "FirstDisbursementDate",
    "PaidInFullDate",
    "ChargeOffDate",
]

# Low-cardinality columns whose value counts are reported.
CATEGORICAL_COLUMNS = [
    "Program",
    "ApprovalFY",
    "BorrState",
    "ProcessingMethod",
    "BusinessType",
    "BusinessAge",
    "LoanStatus",
    "RevolverStatus",
    "FixedorVariableInterestInd",
    "CollateralInd",
    "SoldSecMrktInd",
    "TermInMonths",
]

NUMERIC_COLUMNS = ["GrossApproval", "SBAGuaranteedApproval", "GrossChargeOffAmount"]

# Columns used for the diagnostic quasi-key (no names or street addresses).
QUASI_KEY_COLUMNS = [
    "ApprovalDate",
    "GrossApproval",
    "TermInMonths",
    "NaicsCode",
    "BorrState",
    "ProjectState",
    "BusinessType",
    "LocationID",
]


def read_chunks(path: Path, chunk_rows: int = CHUNK_ROWS):
    """Yield chunks of text-typed rows. Blank cells are kept as empty strings."""
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        encoding="utf-8",
        chunksize=chunk_rows,
        low_memory=False,
    )


def normalise_status(series: pd.Series) -> pd.Series:
    """Map the CSV spelling 'P I F' to the dictionary code 'PIF'."""
    return series.str.strip().str.replace("P I F", "PIF", regex=False)


def _parse_dates(series: pd.Series) -> pd.Series:
    text = series.str.strip()
    return pd.to_datetime(text.where(text != ""), format="%Y-%m-%d", errors="coerce")


class FileAudit:
    """Accumulates aggregates for one file, chunk by chunk."""

    def __init__(self, name: str, header: list[str]):
        self.name = name
        self.header = header
        self.rows = 0
        self.header_ok = None
        self.blank = Counter()
        self.invalid_dates = Counter()
        self.rule_violations = Counter()
        self.status_raw = Counter()
        self.status = Counter()
        self.categories = {c: Counter() for c in CATEGORICAL_COLUMNS}
        self.year = {
            "approval": Counter(),
            "disbursement": Counter(),
            "chargeoff": Counter(),
            "paid_in_full": Counter(),
        }
        self.lag_disb_minus_approval = np.zeros(MAX_DAYS + 1, dtype=np.int64)
        self.lag_negative = 0
        self.lag_negative_buckets = Counter()
        self.lag_too_large = 0
        self.dur_chargeoff = np.zeros(MAX_DAYS + 1, dtype=np.int64)
        self.dur_paid_in_full = np.zeros(MAX_DAYS + 1, dtype=np.int64)
        self.numeric = {
            c: {"n": 0, "invalid": 0, "sum": 0.0, "min": None, "max": None}
            for c in NUMERIC_COLUMNS
        }
        self.row_hashes: list[np.ndarray] = []
        self.quasi_hashes: list[np.ndarray] = []
        self.peak_chunk_bytes = 0
        self.max_approval_date = None
        self.max_asof_date = None

    def update(self, chunk: pd.DataFrame) -> None:
        n = len(chunk)
        self.rows += n
        self.peak_chunk_bytes = max(
            self.peak_chunk_bytes, int(chunk.memory_usage(deep=True).sum())
        )
        if self.header_ok is None:
            # Each file is checked against the official list, not the other files.
            self.header_ok = list(chunk.columns) == OFFICIAL_7A_COLUMNS

        for col in chunk.columns:
            self.blank[col] += int((chunk[col].str.strip() == "").sum())

        # Dates: parse, count malformed, keep parsed values for the rules.
        parsed = {}
        for col in DATE_COLUMNS:
            text = chunk[col].str.strip()
            p = _parse_dates(chunk[col])
            self.invalid_dates[col] += int(((text != "") & p.isna()).sum())
            parsed[col] = p

        ad, fd = parsed["ApprovalDate"], parsed["FirstDisbursementDate"]
        pif, chg, asof = (
            parsed["PaidInFullDate"],
            parsed["ChargeOffDate"],
            parsed["AsOfDate"],
        )

        status = normalise_status(chunk["LoanStatus"])
        self.status_raw.update(chunk["LoanStatus"].str.strip().value_counts().to_dict())
        self.status.update(status.value_counts().to_dict())

        r = self.rule_violations
        r["disbursement_before_approval"] += int((fd < ad).sum())
        r["chargeoff_before_disbursement"] += int((chg < fd).sum())
        r["paid_in_full_before_disbursement"] += int((pif < fd).sum())
        r["both_chargeoff_and_paid_in_full"] += int((chg.notna() & pif.notna()).sum())
        r["approval_after_asof_date"] += int((ad > asof).sum())
        r["disbursement_after_asof_date"] += int((fd > asof).sum())
        r["chargeoff_after_asof_date"] += int((chg > asof).sum())
        r["paid_in_full_after_asof_date"] += int((pif > asof).sum())
        r["chargeoff_status_without_date"] += int(
            ((status == "CHGOFF") & chg.isna()).sum()
        )
        r["chargeoff_date_without_status"] += int(
            ((status != "CHGOFF") & chg.notna()).sum()
        )
        r["paid_in_full_status_without_date"] += int(
            ((status == "PIF") & pif.isna()).sum()
        )
        r["paid_in_full_date_without_status"] += int(
            ((status != "PIF") & pif.notna()).sum()
        )
        r["exit_date_on_cancelled_exempt_or_undisbursed"] += int(
            (
                status.isin(["CANCLD", "EXEMPT", "COMMIT"])
                & (chg.notna() | pif.notna())
            ).sum()
        )
        r["disbursement_date_on_undisbursed"] += int(
            ((status == "COMMIT") & fd.notna()).sum()
        )
        r["chargeoff_before_approval"] += int((chg < ad).sum())
        r["paid_in_full_before_approval"] += int((pif < ad).sum())

        # ApprovalFY must equal the US federal fiscal year of ApprovalDate:
        # calendar year, plus one when the month is October to December.
        fy_text = chunk["ApprovalFY"].str.strip()
        fy_num = pd.to_numeric(fy_text.where(fy_text != ""), errors="coerce")
        expected_fy = ad.dt.year + (ad.dt.month >= 10).astype("Int64")
        r["approval_fy_mismatch"] += int(
            (
                ad.notna() & fy_num.notna() & (fy_num != expected_fy.astype("float"))
            ).sum()
        )
        r["approval_fy_missing_or_invalid"] += int((ad.notna() & fy_num.isna()).sum())

        self._years(ad, fd, chg, pif)
        self._durations(ad, fd, chg, pif)
        self._categories(chunk)
        self._numeric(chunk)
        self._hashes(chunk)

        if ad.notna().any():
            m = ad.max()
            self.max_approval_date = (
                m if self.max_approval_date is None else max(self.max_approval_date, m)
            )
        if asof.notna().any():
            m = asof.max()
            self.max_asof_date = (
                m if self.max_asof_date is None else max(self.max_asof_date, m)
            )

    def _years(self, ad, fd, chg, pif):
        for label, s in (
            ("approval", ad),
            ("disbursement", fd),
            ("chargeoff", chg),
            ("paid_in_full", pif),
        ):
            self.year[label].update(
                s.dropna().dt.year.astype(int).value_counts().to_dict()
            )

    def _durations(self, ad, fd, chg, pif):
        lag = (fd - ad).dt.days.dropna().astype(int).to_numpy()
        neg = lag[lag < 0]
        self.lag_negative += int(neg.size)
        self.lag_negative_buckets["30_or_fewer_days_early"] += int((neg >= -30).sum())
        self.lag_negative_buckets["31_to_365_days_early"] += int(
            ((neg < -30) & (neg >= -365)).sum()
        )
        self.lag_negative_buckets["more_than_365_days_early"] += int((neg < -365).sum())
        self.lag_too_large += int((lag > MAX_DAYS).sum())
        keep = lag[(lag >= 0) & (lag <= MAX_DAYS)]
        self.lag_disb_minus_approval += np.bincount(keep, minlength=MAX_DAYS + 1)

        for series, target in ((chg, self.dur_chargeoff), (pif, self.dur_paid_in_full)):
            d = (series - fd).dt.days.dropna().astype(int).to_numpy()
            d = d[(d >= 0) & (d <= MAX_DAYS)]
            target += np.bincount(d, minlength=MAX_DAYS + 1)

    def _categories(self, chunk):
        for col in CATEGORICAL_COLUMNS:
            self.categories[col].update(chunk[col].str.strip().value_counts().to_dict())

    def _numeric(self, chunk):
        for col in NUMERIC_COLUMNS:
            text = chunk[col].str.strip()
            filled = text[text != ""]
            vals = pd.to_numeric(filled, errors="coerce")
            acc = self.numeric[col]
            acc["invalid"] += int(vals.isna().sum())
            vals = vals.dropna()
            if len(vals):
                acc["n"] += int(len(vals))
                acc["sum"] += float(vals.sum())
                lo, hi = float(vals.min()), float(vals.max())
                acc["min"] = lo if acc["min"] is None else min(acc["min"], lo)
                acc["max"] = hi if acc["max"] is None else max(acc["max"], hi)

    def _hashes(self, chunk):
        self.row_hashes.append(
            pd.util.hash_pandas_object(chunk, index=False).to_numpy(np.uint64)
        )
        self.quasi_hashes.append(
            pd.util.hash_pandas_object(chunk[QUASI_KEY_COLUMNS], index=False).to_numpy(
                np.uint64
            )
        )

    def finalise(self) -> dict:
        rows_h = (
            np.concatenate(self.row_hashes)
            if self.row_hashes
            else np.array([], np.uint64)
        )
        quasi_h = (
            np.concatenate(self.quasi_hashes)
            if self.quasi_hashes
            else np.array([], np.uint64)
        )
        u_rows, c_rows = np.unique(rows_h, return_counts=True)
        u_quasi, c_quasi = np.unique(quasi_h, return_counts=True)
        return {
            "file": self.name,
            "rows": self.rows,
            "header_matches_official": bool(self.header_ok),
            "blank_counts": dict(self.blank),
            "invalid_date_counts": dict(self.invalid_dates),
            "rule_violation_counts": dict(self.rule_violations),
            "status_raw_counts": dict(self.status_raw),
            "status_normalised_counts": dict(self.status),
            "categorical_counts": {k: dict(v) for k, v in self.categories.items()},
            "year_counts": {
                k: {int(y): int(c) for y, c in v.items()} for k, v in self.year.items()
            },
            "lag_disbursement_minus_approval_days": {
                "negative": self.lag_negative,
                "negative_buckets": dict(self.lag_negative_buckets),
                "above_max": self.lag_too_large,
                "histogram": self.lag_disb_minus_approval.tolist(),
            },
            "duration_chargeoff_from_disbursement_days": self.dur_chargeoff.tolist(),
            "duration_paid_in_full_from_disbursement_days": (
                self.dur_paid_in_full.tolist()
            ),
            "numeric": self.numeric,
            "exact_duplicate_rows_within_file": int(self.rows - len(u_rows)),
            "quasi_key_duplicate_rows_within_file": int(self.rows - len(u_quasi)),
            "quasi_key_max_group_size": int(c_quasi.max()) if len(c_quasi) else 0,
            "max_approval_date": str(self.max_approval_date.date())
            if self.max_approval_date is not None
            else None,
            "max_asof_date": str(self.max_asof_date.date())
            if self.max_asof_date is not None
            else None,
            "peak_chunk_bytes_in_memory": self.peak_chunk_bytes,
            "_row_hashes": u_rows,  # kept in memory only, for cross-file checks
            "_quasi_hashes": u_quasi,
        }


def estimate_memory(paths: list[Path], chunk_rows: int = CHUNK_ROWS) -> dict:
    """Measure one chunk and extrapolate the memory needed to hold a whole file.

    Row counts come from a fast byte-count of newlines (exact unless a quoted
    field contains a newline; the audit pass then gives the exact count).
    """
    first = next(iter(read_chunks(paths[0], chunk_rows)))
    bytes_per_row_in_memory = first.memory_usage(deep=True).sum() / len(first)
    total_rows_approx = 0
    total_file_bytes = 0
    for p in paths:
        total_file_bytes += p.stat().st_size
        with p.open("rb") as f:
            total_rows_approx += sum(
                block.count(b"\n") for block in iter(lambda: f.read(1 << 24), b"")
            )
    full_load = bytes_per_row_in_memory * total_rows_approx
    return {
        "chunk_rows_measured": len(first),
        "bytes_per_row_in_memory_measured": float(bytes_per_row_in_memory),
        "total_rows_approx_newline_count": int(total_rows_approx),
        "total_file_bytes": int(total_file_bytes),
        "estimated_full_load_bytes": int(full_load),
        "estimated_full_load_gib": round(full_load / 2**30, 2),
        "note": "A full load needs roughly this much RAM plus a pandas parsing copy. "
        "The audit processes chunks of CHUNK_ROWS rows instead.",
    }


def audit_files(paths: list[Path], chunk_rows: int = CHUNK_ROWS) -> dict:
    """Run the chunked audit on every file and add cross-file checks."""
    header = pd.read_csv(paths[0], nrows=0, dtype=str).columns.tolist()
    per_file = []
    for p in paths:
        fa = FileAudit(p.name, header)
        for chunk in read_chunks(p, chunk_rows):
            fa.update(chunk)
        per_file.append(fa.finalise())

    cross = {}
    for i in range(len(per_file)):
        for j in range(i + 1, len(per_file)):
            a, b = per_file[i], per_file[j]
            key = f"{i + 1}_vs_{j + 1}"
            cross[key] = {
                "files": [a["file"], b["file"]],
                "identical_rows_shared": int(
                    np.intersect1d(a["_row_hashes"], b["_row_hashes"]).size
                ),
                "quasi_key_values_shared": int(
                    np.intersect1d(a["_quasi_hashes"], b["_quasi_hashes"]).size
                ),
            }
    all_rows = np.concatenate([f["_row_hashes"] for f in per_file])
    all_quasi = np.concatenate([f["_quasi_hashes"] for f in per_file])
    cross_summary = {
        "exact_duplicate_rows_across_all_files": int(
            len(all_rows) - len(np.unique(all_rows))
        ),
        "quasi_key_duplicate_groups_across_all_files": int(
            len(all_quasi) - len(np.unique(all_quasi))
        ),
        "pairwise": cross,
    }
    for f in per_file:
        f.pop("_row_hashes")
        f.pop("_quasi_hashes")
    return {"files": per_file, "cross_file": cross_summary, "chunk_rows": chunk_rows}


def write_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)


def main() -> int:
    """Run the audit on the downloaded raw files and write a JSON summary.

    The summary holds aggregates only. It is written to data/interim/audit/,
    which is gitignored.
    """
    import argparse
    import time

    from sme_credit.acquire import load_resources
    from sme_credit.config import load_config

    parser = argparse.ArgumentParser(description="Chunked audit of the SBA 7(a) CSVs.")
    parser.add_argument("--chunk-rows", type=int, default=CHUNK_ROWS)
    parser.add_argument(
        "--estimate-only",
        action="store_true",
        help="Print the memory estimate and stop.",
    )
    args = parser.parse_args()

    cfg = load_config()
    paths = [
        cfg.paths.raw_data / r.name
        for r in load_resources(cfg.paths.root / "configs" / "sba_7a.toml")
    ]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing raw files: {missing}")

    est = estimate_memory(paths, args.chunk_rows)
    print(json.dumps(est, indent=2), flush=True)
    if args.estimate_only:
        return 0

    started = time.time()
    result = audit_files(paths, args.chunk_rows)
    result["memory_estimate"] = est
    result["elapsed_seconds"] = round(time.time() - started, 1)
    out = cfg.paths.interim_data / "audit" / "sba_7a_audit.json"
    write_json(result, out)
    print(f"audit written to {out} in {result['elapsed_seconds']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
