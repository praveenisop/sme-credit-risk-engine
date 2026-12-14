"""Duplicate provenance for the 7(a) files. Fits nothing.

Three different questions, kept apart:

1. exact_source_duplicate: the row is identical to an earlier row in ALL 42 raw fields.
   Only these rows are removed from the analytical sample.
2. match_after_identifier_removal: the row is identical to an earlier row in every
   RETAINED field (after BorrName, BorrStreet, BorrCity, BorrZip and FranchiseName are
   dropped), but not in the raw fields. Identical retained fields do NOT show that the
   loans are the same loan. These rows are kept and reported.
3. quasi_key_repeat: the row shares the eight quasi-key fields with an earlier row
   (audit definition). Repeats are diagnostic only, not evidence of duplicates.

Each class is recorded with the source-row reference of the first matching row
(file name and 0-based row), so every decision can be traced. The provenance file holds
no borrower name, street, city, ZIP or franchise name.

Output: data/interim/duplicates/ (gitignored).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.audit import CHUNK_ROWS, QUASI_KEY_COLUMNS, read_chunks
from sme_credit.labels import label_frame
from sme_credit.sample import _gzip_text_writer, load_spec, policy_from_spec

TECHNICAL_REF = ["source_file", "source_row"]
DROPPED_AT_DEIDENTIFICATION = [
    "BorrName",
    "BorrStreet",
    "BorrCity",
    "BorrZip",
    "FranchiseName",
]
CLASSES = [
    "exact_source_duplicate",
    "match_after_identifier_removal",
    "quasi_key_repeat",
]


def _first_index(h: np.ndarray) -> np.ndarray:
    """For each row, the index of the first row with the same hash."""
    return (
        pd.Series(np.arange(len(h))).groupby(h, sort=False).transform("min").to_numpy()
    )


def build(
    raw_paths: list[Path],
    deid_path: Path,
    out_provenance: Path,
    out_summary: Path,
    spec_path: Path,
    chunk_rows: int = CHUNK_ROWS,
) -> dict:
    policy = policy_from_spec(load_spec(spec_path))
    names: list[str] = []
    rows_no: list[np.ndarray] = []
    h_raw: list[np.ndarray] = []
    file_of: list[np.ndarray] = []

    # Pass 1: raw files. Hash all 42 fields. Keep only hashes and positions.
    for file_no, path in enumerate(raw_paths):
        names.append(path.name)
        offset = 0
        for chunk in read_chunks(path, chunk_rows):
            n = len(chunk)
            h_raw.append(
                pd.util.hash_pandas_object(chunk, index=False).to_numpy(np.uint64)
            )
            rows_no.append(np.arange(offset, offset + n, dtype=np.int64))
            file_of.append(np.full(n, file_no, dtype=np.int16))
            offset += n
    h42 = np.concatenate(h_raw)
    rows_no_all = np.concatenate(rows_no)
    file_all = np.concatenate(file_of)
    total = len(h42)

    # Pass 2: de-identified file, aligned by position. Hash retained fields and
    # quasi-key fields. Labels are used only to report effects on the primary sample.
    h39: list[np.ndarray] = []
    hq: list[np.ndarray] = []
    included: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    pos = 0
    for chunk in pd.read_csv(
        deid_path, dtype=str, keep_default_na=False, chunksize=chunk_rows
    ):
        n = len(chunk)
        if not (
            (
                chunk["source_file"].to_numpy()
                == np.array(names)[file_all[pos : pos + n]]
            ).all()
            and (
                chunk["source_row"].astype(np.int64).to_numpy()
                == rows_no_all[pos : pos + n]
            ).all()
        ):
            raise RuntimeError("de-identified rows do not align with the raw files")
        retained = chunk.drop(columns=TECHNICAL_REF)
        h39.append(
            pd.util.hash_pandas_object(retained, index=False).to_numpy(np.uint64)
        )
        hq.append(
            pd.util.hash_pandas_object(chunk[QUASI_KEY_COLUMNS], index=False).to_numpy(
                np.uint64
            )
        )
        out = label_frame(chunk, policy)
        included.append(out["reason"].str.startswith("included").to_numpy())
        ys.append(out["y"].to_numpy(dtype="float64"))
        pos += n
    if pos != total:
        raise RuntimeError(f"row count mismatch: raw {total}, de-identified {pos}")
    h39_all = np.concatenate(h39)
    hq_all = np.concatenate(hq)
    inc = np.concatenate(included)
    y = np.concatenate(ys)

    # First occurrences and classes.
    idx = np.arange(total)
    first42 = _first_index(h42)
    first39 = _first_index(h39_all)
    firstq = _first_index(hq_all)
    later42 = first42 != idx
    later39 = first39 != idx
    laterq = firstq != idx
    cls = np.full(total, "", dtype=object)
    cls[laterq] = "quasi_key_repeat"
    cls[later39] = "match_after_identifier_removal"
    cls[later42] = "exact_source_duplicate"

    def ref(first: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = np.full(total, "", dtype=object)
        f = first[mask]
        out[mask] = [f"{names[file_all[j]]}#{rows_no_all[j]}" for j in f]
        return out

    # Provenance file: no personal fields, only file names and row positions.
    out_provenance.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_provenance.with_suffix(out_provenance.suffix + ".tmp")
    columns = [
        "source_file",
        "source_row",
        "exact_source_duplicate_of",
        "retained_match_of",
        "quasi_key_repeat_of",
        "duplicate_class",
    ]
    exact_ref = ref(first42, later42)
    retained_ref = ref(first39, later39)
    quasi_ref = ref(firstq, laterq)
    with _gzip_text_writer(tmp) as fh:
        block = 1_000_000
        fh.write(",".join(columns) + "\n")
        for start in range(0, total, block):
            sl = slice(start, min(start + block, total))
            frame = pd.DataFrame(
                {
                    "source_file": np.array(names)[file_all[sl]],
                    "source_row": rows_no_all[sl],
                    "exact_source_duplicate_of": exact_ref[sl],
                    "retained_match_of": retained_ref[sl],
                    "quasi_key_repeat_of": quasi_ref[sl],
                    "duplicate_class": cls[sl],
                }
            )
            frame.to_csv(fh, index=False, header=False)
    tmp.replace(out_provenance)

    # Summary: counts overall and in the primary population.
    by_class_primary = {}
    for c in CLASSES + [""]:
        m = (cls == c) & inc
        by_class_primary[c or "none"] = {
            "rows": int(m.sum()),
            "defaults": int(y[m].sum()),
        }
    n_inc = int(inc.sum())
    d_inc = int(y[inc].sum())
    n_exact = int((later42 & inc).sum())
    d_exact = int(y[later42 & inc].sum())
    n_ret_only = int((later39 & ~later42 & inc).sum())
    d_ret_only = int(y[later39 & ~later42 & inc].sum())
    summary = {
        "raw_rows": total,
        "overall": {
            "exact_source_duplicates_later_copies": int(later42.sum()),
            "retained_field_matches_later_copies": int(later39.sum()),
            "match_only_after_identifier_removal_later_copies": int(
                (later39 & ~later42).sum()
            ),
            "quasi_key_repeats_later_copies": int(laterq.sum()),
        },
        "primary_population": {
            "included_rows": n_inc,
            "defaults": d_inc,
            "default_rate": round(d_inc / n_inc, 6),
            "exact_source_duplicates_removed": n_exact,
            "defaults_among_removed": d_exact,
            "rate_after_removing_exact_duplicates": round(
                (d_inc - d_exact) / (n_inc - n_exact), 6
            ),
            "match_only_after_removal_rows_kept": n_ret_only,
            "defaults_among_those_rows": d_ret_only,
            "rate_if_those_also_removed_sensitivity": round(
                (d_inc - d_exact - d_ret_only) / (n_inc - n_exact - n_ret_only), 6
            ),
            "by_class": by_class_primary,
        },
    }
    out_summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    from sme_credit.acquire import load_resources
    from sme_credit.config import load_config

    cfg = load_config()
    raw = [
        cfg.paths.raw_data / r.name
        for r in load_resources(cfg.paths.root / "configs" / "sba_7a.toml")
    ]
    out_dir = cfg.paths.interim_data / "duplicates"
    summary = build(
        raw,
        cfg.paths.interim_data / "sba_7a_deidentified.csv.gz",
        out_dir / "provenance.csv.gz",
        out_dir / "duplicate_summary.json",
        cfg.paths.root / "configs" / "modelling.toml",
    )
    print(json.dumps(summary["overall"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
