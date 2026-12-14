"""Measure a charge-off severity proxy from the SBA data (aggregates only).

    uv run --locked python -m sme_credit.risk.proxy

What is measured: for sample loans with y = 1 (charged off within five years),
severity = GrossChargeOffAmount / GrossApproval.

What it is NOT:
- Not economic LGD. The SBA file has no recoveries after charge-off, no workout
  costs and no discounting, and the balance outstanding at default is not recorded.
- Not separable into EAD and LGD. The ratio equals (balance at default / approved
  amount) x (amount charged off / balance at default). Using it as "LGD" together
  with EAD = approved amount (CCF = 1) is the only consistent pairing; the engine
  enforces this pairing for the proxy mode.
- Gross of the SBA guarantee: the charged-off balance includes the guaranteed part.

Outputs (aggregates only, no loan rows): reports/phase4/severity_proxy.json and
severity_by_cohort.csv.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

DEID = "data/interim/sba_7a_deidentified.csv.gz"
SAMPLE = "data/processed/sba_7a_modelling_sample.csv.gz"
OUT = "reports/phase4"


def severity_table(merged: pd.DataFrame) -> pd.DataFrame:
    """Merged frame of defaulted loans with GrossApproval and GrossChargeOffAmount."""
    ratio = merged["GrossChargeOffAmount"] / merged["GrossApproval"]
    return merged.assign(severity=ratio.clip(lower=0))


def summarise(s: pd.Series) -> dict[str, float]:
    return {
        "loans": int(s.size),
        "mean": float(s.mean()),
        "median": float(s.median()),
        "p10": float(s.quantile(0.10)),
        "p90": float(s.quantile(0.90)),
        "share_zero": float((s == 0).mean()),
        "share_above_1": float((s > 1).mean()),
    }


def amount_weighted(df: pd.DataFrame) -> float:
    """Sum of charge-offs over sum of approvals: the portfolio-level ratio."""
    return float(df["GrossChargeOffAmount"].sum() / df["GrossApproval"].sum())


def run(root: Path) -> dict:
    sample = pd.read_csv(
        root / SAMPLE,
        usecols=[
            "source_file",
            "source_row",
            "ApprovalFY",
            "window",
            "y",
            "GrossApproval",
        ],
    )
    deid = pd.read_csv(
        root / DEID,
        usecols=["source_file", "source_row", "GrossChargeOffAmount"],
        low_memory=False,
    )
    merged = sample.merge(
        deid, on=["source_file", "source_row"], how="left", validate="one_to_one"
    )
    if merged["GrossChargeOffAmount"].isna().any():
        raise ValueError("sample rows without a charge-off amount field")
    defaulted = severity_table(
        merged[(merged["y"] == 1) & (merged["GrossApproval"] > 0)]
    )

    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    by_cohort = []
    for fy, part in defaulted.groupby("ApprovalFY"):
        all_rows = merged[merged["ApprovalFY"] == fy]
        by_cohort.append(
            {
                "ApprovalFY": int(fy),
                "window": str(part["window"].iloc[0]),
                **summarise(part["severity"]),
                "amount_weighted_severity": amount_weighted(part),
                # realised loss proxy rate for the whole cohort (all loans)
                "cohort_loss_rate_proxy": float(
                    all_rows.loc[all_rows["y"] == 1, "GrossChargeOffAmount"].sum()
                    / all_rows["GrossApproval"].sum()
                ),
                "cohort_default_rate": float(all_rows["y"].mean()),
            }
        )
    pd.DataFrame(by_cohort).to_csv(out / "severity_by_cohort.csv", index=False)

    summary = {
        "definition": "GrossChargeOffAmount / GrossApproval, "
        "loans charged off within 5 years",
        "status": "Measured proxy; not economic LGD "
        "(no recoveries, costs or discounting)",
        "by_window": {
            w: {**summarise(part["severity"]), "amount_weighted": amount_weighted(part)}
            for w, part in defaulted.groupby("window")
        },
        "primary_training_FY1991_2003": {
            **summarise(defaulted.loc[defaulted["ApprovalFY"] <= 2003, "severity"]),
            "amount_weighted": amount_weighted(
                defaulted[defaulted["ApprovalFY"] <= 2003]
            ),
        },
    }
    (out / "severity_proxy.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    summary = run(Path("."))
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
