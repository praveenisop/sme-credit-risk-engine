"""Small-cell disclosure control for published aggregate tables.

A default rate computed from very few loans can reveal individual outcomes (a
group of one loan with rate 1.0 says that loan defaulted). Published tables
therefore blank outcome rates for groups below ``MIN_CELL`` loans. The same
threshold is used for segment metrics (``grouped_metrics(min_rows=500)``).
"""

from __future__ import annotations

import pandas as pd

MIN_CELL = 500

# count column -> outcome columns that must be blank when the count is small
RULES: dict[str, tuple[str, ...]] = {
    "training_loans": ("training_rate",),
}


def suppress_small_cells(df: pd.DataFrame, min_cell: int = MIN_CELL) -> pd.DataFrame:
    out = df.copy()
    for count_col, outcome_cols in RULES.items():
        if count_col not in out.columns:
            continue
        small = pd.to_numeric(out[count_col], errors="coerce") < min_cell
        for col in outcome_cols:
            if col in out.columns:
                out[col] = out[col].astype(float).mask(small)
    return out


def small_cell_violations(df: pd.DataFrame, min_cell: int = MIN_CELL) -> list[str]:
    """Describe any outcome value published for a group below ``min_cell`` loans."""
    problems = []
    for count_col, outcome_cols in RULES.items():
        if count_col not in df.columns:
            continue
        small = pd.to_numeric(df[count_col], errors="coerce") < min_cell
        for col in outcome_cols:
            if col in df.columns and df.loc[small, col].notna().any():
                problems.append(f"{col} shown for groups with {count_col} < {min_cell}")
    return problems


def main(paths: list[str]) -> int:
    """Apply suppression in place to already-written report tables."""
    for p in paths:
        df = pd.read_csv(p)
        suppress_small_cells(df).to_csv(p, index=False)
        print(f"suppressed small cells in {p}")
    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(main(sys.argv[1:]))
