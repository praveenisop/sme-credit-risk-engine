"""Outcome labels for loan-level fixed-horizon default analysis.

This module creates labels and counts. It does NOT fit any model.

Primary target: default within H years of first disbursement (H = 5 by default).

Rules, applied in priority order (the first rule that matches decides the reason):
1. CANCLD or COMMIT: never disbursed, so no exposure -> excluded_not_exposed.
2. Status not in {PIF, CHGOFF, EXEMPT}: excluded_unknown_status.
3. Negative lag (disbursed before approval), only if the policy asks: excluded.
4. PIF batch dates (2005), only if the policy asks: excluded.
5. No disbursement date (and no fallback): excluded_no_start_date.
6. Fixed horizon not fully observed (start + H > AsOfDate): excluded (primary rule).
7. EXEMPT: outcome withheld under FOIA Exemption 4 -> excluded_outcome_withheld
   (primary). Lower and upper bounds are sensitivity scenarios.
8. PIF: repaid, so it cannot default later -> y = 0 (included_repaid).
   The PaidInFullDate value is NOT used, so the 2005 batch does not affect this label.
9. CHGOFF: uses ChargeOffDate.
   - blank -> excluded_chargeoff_no_date
   - after AsOfDate -> excluded_chargeoff_after_asof
   - before disbursement -> excluded_chargeoff_before_start
   - on or before the horizon end -> y = 1 (included_default)
   - after the horizon end -> y = 0 (included_no_default)

Limitation: ChargeOffDate is an observed proxy for default timing, not the true
economic default date (see docs/limitations.md, item 2).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.audit import CHUNK_ROWS

READ_COLUMNS = [
    "source_file",
    "AsOfDate",
    "ApprovalDate",
    "ApprovalFY",
    "FirstDisbursementDate",
    "LoanStatus",
    "ChargeOffDate",
    "PaidInFullDate",
]
DATE_COLUMNS = [
    "AsOfDate",
    "ApprovalDate",
    "FirstDisbursementDate",
    "ChargeOffDate",
    "PaidInFullDate",
]
# Two dates that carry most of the 2005 PIF batch (measured in the full audit).
PIF_BATCH_DATES = ["2005-05-31", "2005-07-31"]
Y_BY_REASON = {
    "included_repaid": 0.0,
    "included_no_default": 0.0,
    "included_default": 1.0,
    "included_exempt_as_zero": 0.0,
    "included_exempt_as_one": 1.0,
    "included_default_nodate": 1.0,
    "included_nodate_as_nondefault": 0.0,
    "included_default_anomaly": 1.0,
}
NODATE_REASON = {
    "exclude": "excluded_chargeoff_no_date",
    "as_default": "included_default_nodate",
    "as_nondefault": "included_nodate_as_nondefault",
}
ANOMALY_REASON = {
    "exclude": {
        "after_asof": "excluded_chargeoff_after_asof",
        "before_start": "excluded_chargeoff_before_start",
    },
    "as_default": {
        "after_asof": "included_default_anomaly",
        "before_start": "included_default_anomaly",
    },
}
EXEMPT_REASON = {
    "exclude": "excluded_outcome_withheld",
    "as_zero": "included_exempt_as_zero",
    "as_one": "included_exempt_as_one",
}


@dataclass(frozen=True)
class LabelPolicy:
    horizon_years: int = 5
    # "disbursement": start = FirstDisbursementDate (primary).
    # "disbursement_or_approval": fall back to ApprovalDate if disbursement is blank.
    origin: str = "disbursement"
    # "complete": require start + H <= AsOfDate (primary).
    # "observed_events": keep loans whose horizon is incomplete if the outcome is known.
    horizon_rule: str = "complete"
    # "exclude" (primary), "as_zero" (lower bound), "as_one" (upper bound).
    exempt: str = "exclude"
    exclude_negative_lag: bool = False
    exclude_pif_batch: bool = False
    # CHGOFF with blank ChargeOffDate:
    # "exclude" (primary), "as_default", "as_nondefault".
    chargeoff_no_date: str = "exclude"
    # CHGOFF dated after AsOfDate or before start:
    # "exclude" (primary), "as_default".
    chargeoff_anomaly: str = "exclude"


def _parse(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def label_frame(df: pd.DataFrame, policy: LabelPolicy) -> pd.DataFrame:
    """Return a frame with columns reason (str) and y (float, NaN when excluded)."""
    if policy.origin not in {"disbursement", "disbursement_or_approval"}:
        raise ValueError(f"unknown origin: {policy.origin}")
    if policy.horizon_rule not in {"complete", "observed_events"}:
        raise ValueError(f"unknown horizon_rule: {policy.horizon_rule}")
    if policy.chargeoff_no_date not in NODATE_REASON:
        raise ValueError(f"unknown chargeoff_no_date: {policy.chargeoff_no_date}")
    if policy.chargeoff_anomaly not in ANOMALY_REASON:
        raise ValueError(f"unknown chargeoff_anomaly: {policy.chargeoff_anomaly}")
    if policy.exempt not in EXEMPT_REASON:
        raise ValueError(f"unknown exempt policy: {policy.exempt}")

    status = df["LoanStatus"].str.strip().replace({"P I F": "PIF"})
    asof = _parse(df["AsOfDate"])
    appr = _parse(df["ApprovalDate"])
    disb = _parse(df["FirstDisbursementDate"])
    chg = _parse(df["ChargeOffDate"])
    pif = _parse(df["PaidInFullDate"])

    if policy.origin == "disbursement":
        start = disb
    else:
        start = disb.fillna(appr)
    horizon_end = start + pd.DateOffset(years=policy.horizon_years)
    horizon_complete = horizon_end <= asof

    conds: list = [
        status.isin(["CANCLD", "COMMIT"]),
        ~status.isin(["PIF", "CHGOFF", "EXEMPT"]),
    ]
    choices: list = ["excluded_not_exposed", "excluded_unknown_status"]
    if policy.exclude_negative_lag:
        conds.append(disb < appr)
        choices.append("excluded_disbursed_before_approval")
    if policy.exclude_pif_batch:
        batch = pd.to_datetime(pd.Series(PIF_BATCH_DATES), format="%Y-%m-%d")
        conds.append((status == "PIF") & pif.isin(batch))
        choices.append("excluded_pif_batch_date")
    conds.append(start.isna())
    choices.append("excluded_no_start_date")
    if policy.horizon_rule == "complete":
        conds.append(~horizon_complete)
        choices.append("excluded_horizon_incomplete")
    conds += [
        status == "EXEMPT",
        status == "PIF",
        chg.isna(),
        chg > asof,
        chg < start,
        chg <= horizon_end,
    ]
    choices += [
        EXEMPT_REASON[policy.exempt],
        "included_repaid",
        NODATE_REASON[policy.chargeoff_no_date],
        ANOMALY_REASON[policy.chargeoff_anomaly]["after_asof"],
        ANOMALY_REASON[policy.chargeoff_anomaly]["before_start"],
        "included_default",
    ]
    reason = pd.Series(
        np.select(conds, choices, default="included_no_default"), index=df.index
    )
    y = reason.map(Y_BY_REASON).astype("float64")
    return pd.DataFrame({"reason": reason, "y": y}, index=df.index)


SCENARIOS: dict[str, LabelPolicy] = {
    "primary_5y": LabelPolicy(),
    "exempt_as_zero_5y": LabelPolicy(exempt="as_zero"),
    "exempt_as_one_5y": LabelPolicy(exempt="as_one"),
    "observed_events_5y": LabelPolicy(horizon_rule="observed_events"),
    "horizon_3y": LabelPolicy(horizon_years=3),
    "horizon_7y": LabelPolicy(horizon_years=7),
    "origin_approval_fallback_5y": LabelPolicy(origin="disbursement_or_approval"),
    "exclude_negative_lag_5y": LabelPolicy(exclude_negative_lag=True),
    "exclude_pif_batch_5y": LabelPolicy(exclude_pif_batch=True),
    "chargeoff_no_date_as_default_5y": LabelPolicy(chargeoff_no_date="as_default"),
    "chargeoff_no_date_as_nondefault_5y": LabelPolicy(
        chargeoff_no_date="as_nondefault"
    ),
    "chargeoff_anomaly_as_default_5y": LabelPolicy(chargeoff_anomaly="as_default"),
}


def _read_chunks(path: Path, chunk_rows: int):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
        usecols=READ_COLUMNS,
        chunksize=chunk_rows,
    )


def summarise(path: Path, chunk_rows: int = CHUNK_ROWS) -> dict:
    """Aggregate labels for every scenario in one pass over the file."""
    counts: dict[str, Counter] = {name: Counter() for name in SCENARIOS}
    parse_failures = Counter()
    pif_batch = Counter()
    rows = 0
    for chunk in _read_chunks(path, chunk_rows):
        rows += len(chunk)
        for col in DATE_COLUMNS:
            raw = chunk[col].str.strip() != ""
            parsed = _parse(chunk[col])
            parse_failures[col] += int((raw & parsed.isna()).sum())
        status = chunk["LoanStatus"].str.strip().replace({"P I F": "PIF"})
        pif_dates = chunk["PaidInFullDate"].str.strip()
        is_pif = status == "PIF"
        pif_batch["pif_rows"] += int(is_pif.sum())
        pif_batch["pif_blank_date"] += int((is_pif & (pif_dates == "")).sum())
        for d in PIF_BATCH_DATES:
            pif_batch[f"pif_on_{d}"] += int((is_pif & (pif_dates == d)).sum())
        for name, policy in SCENARIOS.items():
            out = label_frame(chunk, policy)
            fy = chunk["ApprovalFY"].str.strip()
            for (f, r), n in Counter(zip(fy, out["reason"], strict=True)).items():
                counts[name][(f, r)] += n

    result = {
        "rows": rows,
        "unparseable_nonblank_dates": dict(parse_failures),
        "pif_batch_check": dict(pif_batch),
        "scenarios": {},
    }
    for name, c in counts.items():
        reasons: Counter = Counter()
        by_fy: dict[str, dict[str, int]] = {}
        for (fy, r), n in c.items():
            reasons[r] += n
            cell = by_fy.setdefault(
                fy, {"included": 0, "defaults": 0, "outcome_withheld": 0}
            )
            if r.startswith("included"):
                cell["included"] += n
                if Y_BY_REASON[r] == 1.0:
                    cell["defaults"] += n
            if r == "excluded_outcome_withheld":
                cell["outcome_withheld"] += n
        included = sum(n for r, n in reasons.items() if r.startswith("included"))
        defaults = sum(n for r, n in reasons.items() if Y_BY_REASON.get(r) == 1.0)
        result["scenarios"][name] = {
            "included": included,
            "defaults": defaults,
            "default_rate": round(defaults / included, 6) if included else None,
            "reasons": dict(sorted(reasons.items())),
            "by_approval_fy": {k: by_fy[k] for k in sorted(by_fy)},
        }
    return result


def main() -> int:
    import json

    from sme_credit.config import load_config

    cfg = load_config()
    src = cfg.paths.interim_data / "sba_7a_deidentified.csv.gz"
    result = summarise(src)
    out = cfg.paths.interim_data / "labels_summary.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
