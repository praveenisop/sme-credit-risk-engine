# data/raw

Original, unmodified datasets. **Never committed to git** (see `.gitignore`).

Reasons:
- Privacy: lending records may contain sensitive borrower information.
- Licensing: redistribution rules belong to the data provider.
- Reproducibility: the download step, not a copied file, is the source of truth.

Only this README is tracked in this folder. `tests/test_privacy.py` checks this.

**Status: the four 7(a) CSVs are downloaded and verified. The full-data audit is complete (see [docs/data_dictionary.md](../../docs/data_dictionary.md)).** The files are read-only (mode 0444). Nothing in this folder has been edited.

## Status legend

- **VERIFIED (official page)**: confirmed from the SBA dataset page on 2026-12-14.
- **VERIFIED (HTTP headers)**: confirmed from the server's response headers.
- **VERIFIED (download)**: confirmed from the bytes on disk (size, SHA-256, match to the server's Content-Length).
- **MEASURED (full audit)**: produced by a full-file pass. The audit script and output are named in this file.
- **NOT VERIFIED**: not confirmed by an official source or a full-file check.

## Downloaded files

Download method: `python -m sme_credit.acquire`, using the resource list in [configs/sba_7a.toml](../../configs/sba_7a.toml). Each file was written to a `.part` file, checked against the server's Content-Length (146,535,485 / 318,696,252 / 255,300,948 / 188,484,797 bytes), then renamed and made read-only. The first and last 16 KB of each file matched the bytes sampled earlier. Each file ends with a complete record and a LF.

| File | Bytes | SHA-256 | Downloaded (UTC) | Attempts | Status |
|---|---|---|---|---|---|
| `FOIA_7a_FY1991_FY1999_asof_260930.csv` | 146,535,485 | `d28df8e5d78a7aedcfb03693c5d42f0f0a38557470b5c8201cafce326e5c567d` | 2026-12-14 00:46:37 | 1 | VERIFIED (download) |
| `FOIA_7a_FY2000_FY2009_asof_260930.csv` | 318,696,252 | `e0122bce7e468fc1c4bb6f0a24100bfa0ead8c6065332a2b28cb01671ba5273e` | 2026-12-14 00:46:57 | 1 | VERIFIED (download) |
| `FOIA_7a_FY2010_FY2019_asof_260930.csv` | 255,300,948 | `39aa32b71fb5dbb4bfb178c9b3d597c92bb6903622027c2f8360d13e57d0abb2` | 2026-12-14 00:47:12 | 1 | VERIFIED (download) |
| `FOIA_7a_FY2020_Present_asof_260930.csv` | 188,484,797 | `b56194df6da2c22c318fcfc9f8f087152bc54e2be391c4cc70316514c37ef8e6` | 2026-12-14 00:47:26 | 1 | VERIFIED (download) |

Dataset page: https://data.sba.gov/dataset/7a-504-foia

Source URLs (all `https://data.sba.gov/sites/default/files/uploaded_resources/`): each file name above, with the same name. Server `Last-Modified` for all four: 30 October 2026, 15:41–15:46 GMT. The manifest with these values is `data/raw/download_manifest.json`. It contains no borrower-level content and is gitignored.

Total: 909,017,482 bytes.

The data dictionary workbook is at https://data.sba.gov/sites/default/files/uploaded_resources/7a_504_foia_data_dictionary.xlsx (24,529 bytes, SHA-256 `777ba97a6f92e325f79905610816cb59d41f1971cd964c54dc30ef02730a3941`). It was not stored here. It is documentation, kept in a scratch folder outside the repository.

## Full-data audit

Script: `python -m sme_credit.audit` (module `src/sme_credit/audit.py`). Output: `data/interim/audit/sba_7a_audit.json` (gitignored, aggregates only). It reads each file in 100,000-row chunks. Run time: about 65 seconds. Peak memory per chunk: about 241 MB.

Headline measurements (MEASURED, full audit):

| File | Rows | Header matches official list |
|---|---|---|
| FY1991–FY1999 | 337,033 | yes |
| FY2000–FY2009 | 690,333 | yes |
| FY2010–FY2019 | 545,751 | yes |
| FY2020–Present | 403,644 | yes |
| **Total** | **1,976,761** | **yes, all four** |

- **Loan identifier:** none. `LoanNr_ChkDgt` is absent from all four headers and from the official dictionary. No other column is a loan number.
- **Borrower identifier:** none. Borrower fields are name, street, city, state and ZIP.
- **Exact duplicate rows (all 42 fields identical):** 1,923 in total, 0.097% of rows (113, 278, 1,136 and 396 by file). Whether these are true duplicate records or distinct loans with identical content is NOT VERIFIED.
- **Cross-file overlap:** 0 identical rows and 0 shared quasi-key values between any pair of files. This is expected by construction, because each file covers a disjoint approval-date window. It does not prove that no loan has been split across windows.
- **Date validity:** all dates parse as `YYYY-MM-DD`. There are 0 invalid dates.
- **Fiscal-year check:** `ApprovalFY` matches the fiscal year of `ApprovalDate` in all rows (0 mismatches).

The full set of rule counts, blank counts, histograms and value counts is in the JSON output and summarised in the data dictionary.

## De-identified working dataset

Script: `python -m sme_credit.deidentify`. Output: `data/interim/sba_7a_deidentified.csv.gz` (about 120 MB) and `sba_7a_deidentified.summary.json`. Both are gitignored.

- Drops `BorrName`, `BorrStreet`, `BorrCity`, `BorrZip` and `FranchiseName` (a business name). `BorrState` is kept.
- Output now has 39 columns (42 minus 5, plus 2 technical references).
- Normalises `LoanStatus` `P I F` to `PIF` (1,189,078 rows) and strips the padding in `Program`.
- Adds `source_file` and `source_row`. `source_row` is a 0-based position in the source file, for tracing a row back to its source. It is **not** a loan identifier.
- Row check: 1,976,761 in and 1,976,761 out.

## Date discrepancy: page "last modified" versus file headers

| Date | Source | What it is |
|---|---|---|
| 28 April 2026 | Dataset page, "Last modified" row | A dataset-level metadata field, typed in by hand. No time, no time zone. |
| 30 October 2026, 15:41–15:46 GMT | `Last-Modified` header on each 7(a) CSV | The origin server's time for the uploaded file. |
| 21 July 2026 | `Last-Modified` header on the dictionary | The origin server's time for the dictionary file. |
| 30 September 2026 | Dataset page, file names, and `AsOfDate` in every record | The as-of date of the content. |

- The page's "Last modified" date **cannot describe the current data**. It is earlier than the data's own as-of date.
- The file headers show the files were uploaded on 30 October 2026.
- **Hypothesis, not verified:** the dataset record was not updated when the files were replaced.

## Licence and redistribution

| Source | What it says | Status |
|---|---|---|
| Dataset page, "License" field | "U.S. Government Works" | VERIFIED (official page) |
| SBA.gov "About the SBA.gov website" page, "Disclaimer" section (https://www.sba.gov/about-sba/open-government/about-sbagov-website/disclaimer) | "Government information on SBA.gov is in the public domain. Public domain information may be freely distributed and copied, but it is requested that in any subsequent use, SBA's information be given appropriate acknowledgement." The same section warns that some content may be protected by copyright, owned by third parties. | VERIFIED (official page). **Applies to SBA.gov information. Whether it covers the data.sba.gov resources is NOT VERIFIED.** |
| Dataset-specific terms beyond the licence field | None found on the dataset page | NOT VERIFIED (not found, not confirmed absent) |

Interpretation for the project (**assumption**): the data is a US government work, so local analysis is not restricted. Acknowledge the SBA as the source in every output. Redistribution is still ruled out by our own rule. Raw data is never committed.

The FOIA page and the privacy policy linked from the dataset page returned the same "About the SBA.gov website" page, not their own content. Their content is **NOT VERIFIED**.

## Scope reminder

This is US lending data. It is a proxy for, not a substitute for, UK or German SME lending. See [docs/limitations.md](../../docs/limitations.md).

## How to add a dataset (rule for future stages)

1. Record the row in the register above, with the source, date and licence.
2. Record a SHA-256 checksum of the downloaded file so later runs can prove they used the same file.
3. Keep the download step in code, so the dataset can be rebuilt from the source.
4. Confirm the file is ignored by git (`git check-ignore -v <file>`) before any commit.
