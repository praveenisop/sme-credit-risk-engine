"""Typed loader and temporal split masks for the frozen modelling sample.

The sample is read as text first, then each column is converted explicitly. A value
that cannot be converted raises an error instead of being silently coerced.

Column classes are defined here and checked by sme_credit.validate:
- OUTCOME and POST_APPROVAL fields must never be predictors.
- LENDER and PERSONAL fields are excluded from the baseline.
- REFERENCE fields are technical row references, not predictors.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

REFERENCE_COLUMNS = ("source_file", "source_row")
TARGET = "y"
WINDOW = "window"
COHORT = "ApprovalFY"

NUMERIC_FEATURES = ("GrossApproval", "SBAGuaranteedApproval", "TermInMonths")
CATEGORICAL_FEATURES = (
    "RevolverStatus",
    "ProcessingMethod",
    "NaicsSector",
    "BorrState",
    "ProjectState",
    "BusinessType",
    "BusinessAge",
    "FranchiseStatus",
    "CollateralInd",
)
OUTCOME_FIELDS = frozenset(
    {"LoanStatus", "ChargeOffDate", "PaidInFullDate", "GrossChargeOffAmount"}
)
POST_APPROVAL_FIELDS = frozenset(
    {"FirstDisbursementDate", "JobsSupported", "SoldSecMrktInd"}
)
LENDER_FIELDS = frozenset(
    {
        "LocationID",
        "BankName",
        "BankFDICNumber",
        "BankNCUANumber",
        "BankStreet",
        "BankCity",
        "BankState",
        "BankZip",
    }
)
UNVERIFIED_TIMING_FIELDS = frozenset(
    {"InitialInterestRate", "FixedorVariableInterestInd", "FranchiseCode"}
)
PERSONAL_FIELDS = frozenset(
    {"BorrName", "BorrStreet", "BorrCity", "BorrZip", "FranchiseName"}
)
PROGRAM_FIELDS = frozenset({"AsOfDate", "Program", "NaicsDescription"})
FORBIDDEN_IN_SAMPLE = (
    OUTCOME_FIELDS
    | POST_APPROVAL_FIELDS
    | LENDER_FIELDS
    | UNVERIFIED_TIMING_FIELDS
    | PERSONAL_FIELDS
    | PROGRAM_FIELDS
)
WINDOW_ORDER = ("development", "validation", "test", "stress")


def load_spec(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def windows_from_spec(spec: dict) -> dict[str, tuple[int, int]]:
    return {k: (int(v[0]), int(v[1])) for k, v in spec["windows"].items()}


def window_for_year(fy: int, windows: dict[str, tuple[int, int]]) -> str | None:
    for name in WINDOW_ORDER:
        lo, hi = windows[name]
        if lo <= fy <= hi:
            return name
    return None


def load_sample(path: Path) -> pd.DataFrame:
    """Read the modelling sample with explicit, strict column types."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df["source_row"] = df["source_row"].astype("int64")
    df[COHORT] = df[COHORT].astype("int16")
    df[TARGET] = df[TARGET].astype("int8")
    for col in NUMERIC_FEATURES:
        df[col] = df[col].astype("float64")
    for col in CATEGORICAL_FEATURES + (WINDOW,):
        df[col] = df[col].astype("category")
    return df


def split_masks(
    df: pd.DataFrame, windows: dict[str, tuple[int, int]]
) -> dict[str, np.ndarray]:
    """Boolean masks per window. Raises if a row's window disagrees with its year.

    Each approval year belongs to exactly one window, so cohorts never cross a split.
    """
    expected = df[COHORT].map(lambda fy: window_for_year(int(fy), windows))
    if (expected.astype(str) != df[WINDOW].astype(str)).any():
        raise ValueError("window column disagrees with the year-based windows")
    return {name: (df[WINDOW] == name).to_numpy() for name in WINDOW_ORDER}
