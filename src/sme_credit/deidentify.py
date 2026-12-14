"""Create the de-identified working dataset from the raw 7(a) CSVs.

What it does:
- Drops borrower direct and quasi-identifiers: BorrName, BorrStreet, BorrCity,
  BorrZip, and the business name FranchiseName.
- Keeps BorrState, lender fields and every loan-level field.
- Normalises two spelling issues, and records each change in a sidecar file:
    LoanStatus 'P I F' -> 'PIF' (the dictionary code)
    Program ' 7A' -> '7A' (strip whitespace)
- Adds source_file and source_row. source_row is the 0-based data-row position
  inside the source file. It is a technical position for tracing a row back to
  its source. It is NOT a loan identifier and must not be treated as one.

Output: data/interim/ (gitignored). The raw inputs are only read, never modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from sme_credit.audit import CHUNK_ROWS, read_chunks
from sme_credit.sample import _gzip_text_writer

# FranchiseName is a business name. It is not needed: FranchiseCode carries the
# franchise signal. Dropped to keep business names out of the working dataset.
DROP_COLUMNS = ["BorrName", "BorrStreet", "BorrCity", "BorrZip", "FranchiseName"]

NORMALISATIONS = {
    "LoanStatus": {"P I F": "PIF"},
}
STRIP_COLUMNS = ["Program", "LoanStatus"]


def _clean(chunk: pd.DataFrame, source_name: str, row_offset: int) -> pd.DataFrame:
    out = chunk.drop(columns=DROP_COLUMNS)
    for col in STRIP_COLUMNS:
        out[col] = out[col].str.strip()
    for col, mapping in NORMALISATIONS.items():
        out[col] = out[col].replace(mapping)
    out.insert(0, "source_row", range(row_offset, row_offset + len(chunk)))
    out.insert(0, "source_file", source_name)
    return out


def deidentify(paths: list[Path], out_path: Path, chunk_rows: int = CHUNK_ROWS) -> dict:
    """Write the de-identified file and return a summary dictionary."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    rows_in = 0
    rows_out = 0
    columns_out: list[str] | None = None
    status_changes = 0

    with _gzip_text_writer(tmp) as f:
        for path in paths:
            offset = 0
            for chunk in read_chunks(path, chunk_rows):
                rows_in += len(chunk)
                status_changes += int(
                    (chunk["LoanStatus"].str.strip() == "P I F").sum()
                )
                cleaned = _clean(chunk, path.name, offset)
                cleaned.to_csv(f, index=False, header=columns_out is None)
                if columns_out is None:
                    columns_out = list(cleaned.columns)
                rows_out += len(cleaned)
                offset += len(chunk)

    if rows_in != rows_out:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"row count changed during de-identification: {rows_in} -> {rows_out}"
        )
    tmp.replace(out_path)

    summary = {
        "output": out_path.name,
        "rows_in": rows_in,
        "rows_out": rows_out,
        "dropped_columns": DROP_COLUMNS,
        "added_columns": ["source_file", "source_row"],
        "columns_out": columns_out,
        "normalisations": {
            "LoanStatus": "'P I F' -> 'PIF' (" + str(status_changes) + " rows)",
            "stripped_whitespace_columns": STRIP_COLUMNS,
        },
        "source_row_meaning": (
            "0-based data-row position within source_file. Not a loan identifier."
        ),
    }
    sidecar = out_path.with_suffix("").with_suffix(".summary.json")
    sidecar.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    from sme_credit.acquire import load_resources
    from sme_credit.config import load_config

    cfg = load_config()
    paths = [
        cfg.paths.raw_data / r.name
        for r in load_resources(cfg.paths.root / "configs" / "sba_7a.toml")
    ]
    out = cfg.paths.interim_data / "sba_7a_deidentified.csv.gz"
    summary = deidentify(paths, out)
    print(
        json.dumps({k: v for k, v in summary.items() if k != "columns_out"}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
