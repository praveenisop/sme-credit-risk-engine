"""Build the fixed modelling sample and its manifest. Fits no model.

Inputs:
- the de-identified file (one row per source row, same order as the raw files);
- the duplicate provenance file (see sme_credit.duplicates).

Rules, in order:
1. Primary population from the label rules (sme_credit.labels, configs/modelling.toml).
2. Remove only verified exact source duplicates (later copies, identical in all 42
   raw fields). Rows matching only after identifier removal, and quasi-key repeats,
   are kept.
3. Keep the approved windows (by ApprovalFY). Write baseline features only.

Derived features:
- NaicsSector: first two characters of NaicsCode. Blank becomes "unknown".
- FranchiseStatus: "coded" if FranchiseCode is present, otherwise "unknown".
  Blank is never read as "not franchised".

Two passes, bounded memory. The sample has technical references (source_file,
source_row) and approval-time features only. No borrower or business name, street, city
or ZIP.

Output: data/processed/ (gitignored). The manifest holds the specification hash, input
and output SHA-256, counts, maturity, the horizon check per cohort, missingness by
approval year and Wilson intervals.
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import json
import math
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.audit import CHUNK_ROWS
from sme_credit.labels import LabelPolicy, label_frame

TECHNICAL_REF = ["source_file", "source_row"]
WINDOW_ORDER = ["development", "validation", "test", "stress"]
UNKNOWN = "unknown"
EXPLICIT_UNKNOWN_FIELDS = (
    "BorrState",
    "ProjectState",
    "BusinessType",
    "BusinessAge",
    "CollateralInd",
)


@contextlib.contextmanager
def _gzip_text_writer(path: Path):
    """Text writer to a gzip file with mtime 0, so equal content gives equal bytes."""
    with (
        open(path, "wb") as raw,
        gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as gz,
        io.TextIOWrapper(gz, encoding="utf-8", newline="") as text,
    ):
        yield text


def load_spec(path: Path) -> dict:
    return tomllib.loads(path.read_text(encoding="utf-8"))


def policy_from_spec(spec: dict) -> LabelPolicy:
    s = spec["spec"]
    return LabelPolicy(
        horizon_years=s["horizon_years"],
        origin=s["origin"],
        horizon_rule=s["horizon_rule"],
        exempt=s["exempt"],
        exclude_negative_lag=s["exclude_negative_lag"],
        exclude_pif_batch=s["exclude_pif_batch"],
        chargeoff_no_date=s["chargeoff_no_date"],
        chargeoff_anomaly=s["chargeoff_anomaly"],
    )


def window_of(fy: int | None, windows: dict) -> str | None:
    if fy is None:
        return None
    for name in WINDOW_ORDER:
        lo, hi = windows[name]
        if lo <= fy <= hi:
            return name
    return None


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95% Wilson score interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _features(chunk: pd.DataFrame) -> pd.DataFrame:
    out = chunk.copy()
    naics = out["NaicsCode"].str.strip()
    out["NaicsSector"] = naics.str[:2].where(naics != "", UNKNOWN)
    franchise = out["FranchiseCode"].str.strip()
    out["FranchiseStatus"] = np.where(franchise == "", UNKNOWN, "coded")
    # Every other categorical baseline field gets an explicit level for blanks.
    for col in EXPLICIT_UNKNOWN_FIELDS:
        value = out[col].str.strip()
        out[col] = value.where(value != "", UNKNOWN)
    return out


def _parse(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="%Y-%m-%d", errors="coerce")


def _chunks(path: Path, chunk_rows: int):
    return pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunk_rows)


def build(
    src: Path,
    provenance: Path,
    out_csv: Path,
    out_manifest: Path,
    spec_path: Path,
    chunk_rows: int = CHUNK_ROWS,
) -> dict:
    spec = load_spec(spec_path)
    policy = policy_from_spec(spec)
    windows = {k: tuple(v) for k, v in spec["windows"].items()}
    features = spec["features"]["baseline"]
    horizon = spec["spec"]["horizon_years"]
    thresholds = spec["maturity"]

    # ---- Pass 1: labels, provenance, maturity, missingness -----------------
    included: list[pd.Series] = []
    exact_later: list[pd.Series] = []
    nonpositive: list[pd.Series] = []
    fy_parts: list[pd.Series] = []
    exclude_nonpos = spec["spec"].get("exclude_nonpositive_approval", False)
    reason_by_fy: Counter = Counter()
    disbursed_by_fy: Counter = Counter()
    unknown_by_fy: dict[str, Counter] = {}
    max_start: dict[str, pd.Timestamp] = {}
    asof_max: pd.Timestamp | None = None
    rows = 0
    for deid, prov in zip(
        _chunks(src, chunk_rows), _chunks(provenance, chunk_rows), strict=True
    ):
        if not (
            (deid["source_file"].to_numpy() == prov["source_file"].to_numpy()).all()
            and (deid["source_row"].to_numpy() == prov["source_row"].to_numpy()).all()
        ):
            raise RuntimeError("provenance rows do not align with the sample input")
        rows += len(deid)
        out = label_frame(deid, policy)
        included.append(out["reason"].str.startswith("included"))
        exact_later.append(prov["exact_source_duplicate_of"].str.strip() != "")
        nonpositive.append(pd.to_numeric(deid["GrossApproval"]) <= 0)
        fy = deid["ApprovalFY"].str.strip()
        fy_parts.append(pd.to_numeric(fy, errors="coerce"))
        for (f, r), n in Counter(zip(fy, out["reason"], strict=True)).items():
            reason_by_fy[(f, r)] += n
        start = _parse(deid["FirstDisbursementDate"])
        for f, s in zip(fy, start, strict=True):
            if pd.notna(s):
                disbursed_by_fy[f] += 1
                if f not in max_start or s > max_start[f]:
                    max_start[f] = s
        feat = _features(deid)
        for f, a, b, c in zip(
            fy,
            feat["NaicsSector"] == UNKNOWN,
            feat["InitialInterestRate"].str.strip() == "",
            feat["FranchiseStatus"] == UNKNOWN,
            strict=True,
        ):
            cell = unknown_by_fy.setdefault(f, Counter())
            cell["rows"] += 1
            cell["naics_unknown"] += int(a)
            cell["interest_rate_blank"] += int(b)
            cell["franchise_unknown"] += int(c)
        asof = _parse(deid["AsOfDate"]).max()
        if pd.notna(asof) and (asof_max is None or asof > asof_max):
            asof_max = asof

    inc_all = pd.concat(included, ignore_index=True).to_numpy()
    exact_all = pd.concat(exact_later, ignore_index=True).to_numpy()
    nonpos_all = pd.concat(nonpositive, ignore_index=True).to_numpy()
    keep_all = inc_all & ~exact_all
    fy_all = pd.concat(fy_parts, ignore_index=True).to_numpy()
    inwin_all = np.array(
        [window_of(None if pd.isna(v) else int(v), windows) is not None for v in fy_all]
    )
    nonpos_in_primary = int((inc_all & nonpos_all).sum())
    if exclude_nonpos:
        keep_all = keep_all & ~nonpos_all
    # Counted separately so the manifest never mixes populations: duplicates
    # removed from the modelling windows, and exact copies in cohorts outside
    # the windows (never written, so nothing is removed from the sample for them).
    exact_removed_in_windows = int((inc_all & exact_all & inwin_all).sum())
    exact_outside_windows = int((inc_all & exact_all & ~inwin_all).sum())

    # ---- Maturity per approval year and per window ------------------------
    maturity: dict[str, dict] = {}
    for f in sorted({f for f, _ in reason_by_fy}):
        inc_n = sum(
            n
            for (ff, r), n in reason_by_fy.items()
            if ff == f and r.startswith("included")
        )
        withheld = reason_by_fy.get((f, "excluded_outcome_withheld"), 0)
        incomplete = reason_by_fy.get((f, "excluded_horizon_incomplete"), 0)
        disb = disbursed_by_fy.get(f, 0)
        ms = max_start.get(f)
        latest_end = None if ms is None else ms + pd.DateOffset(years=horizon)
        maturity[f] = {
            "approved_rows": sum(n for (ff, _), n in reason_by_fy.items() if ff == f),
            "disbursed_rows": disb,
            "included_rows": inc_n,
            "horizon_incomplete_rows": incomplete,
            "outcome_withheld_rows": withheld,
            "censored_share_of_disbursed": round(incomplete / disb, 6)
            if disb
            else None,
            "withheld_share_of_resolved": round(withheld / (inc_n + withheld), 6)
            if inc_n + withheld
            else None,
            "latest_disbursement": None if ms is None else ms.date().isoformat(),
            "latest_horizon_end": None
            if latest_end is None
            else latest_end.date().isoformat(),
        }
    verdicts: dict[str, dict] = {}
    for w in WINDOW_ORDER:
        lo, hi = windows[w]
        fys_w = [v for f, v in maturity.items() if lo <= int(f) <= hi]
        disb = sum(v["disbursed_rows"] for v in fys_w)
        inc_rows = sum(v["horizon_incomplete_rows"] for v in fys_w)
        resolved = sum(v["included_rows"] + v["outcome_withheld_rows"] for v in fys_w)
        withheld = sum(v["outcome_withheld_rows"] for v in fys_w)
        censored = inc_rows / disb if disb else float("nan")
        withheld_share = withheld / resolved if resolved else float("nan")
        verdicts[w] = {
            "censored_share_of_disbursed": round(censored, 6),
            "withheld_share_of_resolved": round(withheld_share, 6),
            "censored_max": thresholds["censored_max"],
            "withheld_max": thresholds["withheld_max"],
            "passes": bool(
                censored <= thresholds["censored_max"]
                and withheld_share <= thresholds["withheld_max"]
            ),
        }

    # ---- Pass 2: write sample rows and check the horizon per cohort -------
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_csv.with_suffix(out_csv.suffix + ".tmp")
    offset = 0
    written: Counter = Counter()
    y_counts: Counter = Counter()
    missing: Counter = Counter()
    levels: dict[str, Counter] = {c: Counter() for c in features}
    max_end_by_fy: dict[str, pd.Timestamp] = {}
    horizon_violations = 0
    header_written = False
    with _gzip_text_writer(tmp) as fh:
        for chunk in _chunks(src, chunk_rows):
            n = len(chunk)
            sel = keep_all[offset : offset + n]
            offset += n
            if not sel.any():
                continue
            feat = _features(chunk)
            out = label_frame(chunk, policy)
            fy_text = feat["ApprovalFY"].str.strip()
            fy_num = pd.to_numeric(fy_text, errors="coerce")
            win = pd.Series(
                [window_of(None if pd.isna(v) else int(v), windows) for v in fy_num],
                index=chunk.index,
            )
            mask = pd.Series(sel, index=chunk.index) & win.notna()
            if not mask.any():
                continue
            block = pd.DataFrame(
                {
                    "source_file": feat.loc[mask, "source_file"],
                    "source_row": feat.loc[mask, "source_row"],
                    "ApprovalFY": fy_text[mask],
                    "window": win[mask],
                    "y": out.loc[mask, "y"].astype("int64"),
                }
            )
            for c in features:
                block[c] = feat.loc[mask, c]
            start_b = _parse(feat.loc[mask, "FirstDisbursementDate"])
            asof_b = _parse(feat.loc[mask, "AsOfDate"])
            hend_b = start_b + pd.DateOffset(years=horizon)
            horizon_violations += int((hend_b > asof_b).sum())
            for f, e in zip(fy_text[mask], hend_b, strict=True):
                if pd.notna(e) and (f not in max_end_by_fy or e > max_end_by_fy[f]):
                    max_end_by_fy[f] = e
            block.to_csv(fh, index=False, header=not header_written)
            header_written = True
            for w, k in Counter(block["window"]).items():
                written[w] += k
            for (w, yv), k in Counter(
                zip(block["window"], block["y"], strict=True)
            ).items():
                y_counts[(w, int(yv))] += k
            for c in features:
                missing[c] += int((block[c].str.strip() == "").sum())
                levels[c].update(block[c].str.strip())
    if not header_written:
        raise RuntimeError("no rows selected; check the specification")
    tmp.replace(out_csv)

    # Cohort horizon check: for each approval year in the sample, the latest
    # horizon end must be on or before the cut-off (AsOfDate).
    cutoff_checks = {
        f: {
            "max_horizon_end_in_sample": e.date().isoformat(),
            "cutoff": asof_max.date().isoformat(),
            "on_or_before_cutoff": bool(e <= asof_max),
        }
        for f, e in sorted(max_end_by_fy.items())
    }

    # ---- Manifest ----------------------------------------------------------
    y_by_window = {}
    for w in WINDOW_ORDER:
        k1 = y_counts.get((w, 1), 0)
        k0 = y_counts.get((w, 0), 0)
        n = k0 + k1
        lo, hi = wilson(k1, n)
        y_by_window[w] = {
            "rows": n,
            "defaults": k1,
            "default_rate": round(k1 / n, 6) if n else None,
            "wilson95": [round(lo, 6), round(hi, 6)] if n else None,
        }
    manifest = {
        "output": out_csv.name,
        "output_sha256": _sha256(out_csv),
        "output_rows": sum(written.values()),
        "input": src.name,
        "input_sha256": _sha256(src),
        "input_rows": rows,
        "provenance": provenance.name,
        "provenance_sha256": _sha256(provenance),
        "spec_file": spec_path.name,
        "spec_sha256": hashlib.sha256(spec_path.read_bytes()).hexdigest(),
        "random_seed": spec["spec"]["random_seed"],
        "split_rule": "by ApprovalFY; each cohort entirely in one window",
        "exact_source_duplicates_removed_from_sample": exact_removed_in_windows,
        "exact_source_duplicates_outside_windows": exact_outside_windows,
        "nonpositive_gross_approval_in_primary": nonpos_in_primary,
        "nonpositive_gross_approval_excluded": bool(exclude_nonpos),
        "horizon_violations_in_sample": horizon_violations,
        "cohort_horizon_check": cutoff_checks,
        "windows": {k: list(v) for k, v in windows.items()},
        "by_window": y_by_window,
        "maturity_by_approval_fy": maturity,
        "maturity_verdict_by_window": verdicts,
        "unknown_by_approval_fy": {
            f: dict(c) for f, c in sorted(unknown_by_fy.items())
        },
        "missing_in_sample": {c: missing[c] for c in features},
        "distinct_levels_in_sample": {c: len(levels[c]) for c in features},
        "feature_columns": features,
        "columns": ["source_file", "source_row", "ApprovalFY", "window", "y"]
        + features,
    }
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    from sme_credit.config import load_config

    cfg = load_config()
    src = cfg.paths.interim_data / "sba_7a_deidentified.csv.gz"
    provenance = cfg.paths.interim_data / "duplicates" / "provenance.csv.gz"
    spec_path = cfg.paths.root / "configs" / "modelling.toml"
    out_dir = cfg.paths.processed_data
    m = build(
        src,
        provenance,
        out_dir / "sba_7a_modelling_sample.csv.gz",
        out_dir / "sba_7a_modelling_sample.manifest.json",
        spec_path,
    )
    print(json.dumps({k: m[k] for k in ("output_rows", "by_window")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
