"""Event dates for the modelling sample, joined from the de-identified file.

The modelling sample keeps features and the five-year label only. Validation
(approval-month blocks) and survival analysis (event timing) need dates, which
are joined on the technical reference (source_file, source_row). No borrower
field is read. Output is loan-level and therefore written under data/ (gitignored).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

DATE_COLUMNS = [
    "AsOfDate",
    "ApprovalDate",
    "FirstDisbursementDate",
    "PaidInFullDate",
    "ChargeOffDate",
]
READ_COLUMNS = [
    "source_file",
    "source_row",
    "ApprovalFY",
    "LoanStatus",
    "GrossChargeOffAmount",
    *DATE_COLUMNS,
]
KEY = ["source_file", "source_row"]


def read_dates(deidentified: Path) -> pd.DataFrame:
    df = pd.read_csv(
        deidentified, usecols=READ_COLUMNS, dtype=str, keep_default_na=False
    )
    df["source_row"] = df["source_row"].astype("int64")
    for c in DATE_COLUMNS:
        df[c] = pd.to_datetime(df[c], format="%Y-%m-%d", errors="coerce")
    df["GrossChargeOffAmount"] = pd.to_numeric(
        df["GrossChargeOffAmount"], errors="coerce"
    )
    df["ApprovalFY"] = pd.to_numeric(df["ApprovalFY"], errors="coerce")
    return df


def join_dates(sample: pd.DataFrame, dates: pd.DataFrame) -> pd.DataFrame:
    """Left-join dates onto the sample; every sample row must find exactly one match."""
    cols = [c for c in dates.columns if c not in sample.columns or c in KEY]
    out = sample.merge(dates[cols], on=KEY, how="left", validate="one_to_one")
    missing = out["LoanStatus"].isna().sum()
    if missing:
        raise ValueError(
            f"{missing} sample rows have no match in the de-identified file"
        )
    return out


def load(root: Path, sample: pd.DataFrame, cache: Path | None = None) -> pd.DataFrame:
    """Sample with dates, cached as a gitignored loan-level file."""
    if cache is not None and cache.exists():
        dates = pd.read_pickle(cache)
    else:
        dates = read_dates(root / "data/interim/sba_7a_deidentified.csv.gz")
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            dates.to_pickle(cache)
    return join_dates(sample, dates)
