# Project status

Stage numbers follow the roadmap in [CLAUDE.md](../CLAUDE.md). Stage numbers are not reused or renumbered here.

## Current position

| Stage | Name | Status |
|---|---|---|
| 0 | Setup | **Complete** |
| 1 | Data acquisition and documentation | **Complete.** Four 7(a) CSVs downloaded, verified and audited in full. De-identified working dataset created. |
| 2 | Exploratory analysis and data-quality checks | **In progress.** Full-data audit, target definition, label construction and exclusion policy done. Exploratory analysis of approval-time predictors not started. |
| 3 to 13 | See CLAUDE.md | Not started |

No model has been trained. No monthly panel has been built. No performance number exists.

Approved on 2026-12-14: loan-level fixed-horizon default classification, five-year target, with the conditions listed in [docs/modelling_design.md](modelling_design.md).

## Stage 0: completed work

| Item | Files |
|---|---|
| Ruff lint and format configuration (`ruff 0.17.7`) | `pyproject.toml`, `uv.lock` |
| Configuration loader (seed and paths) | `configs/base.toml`, `src/sme_credit/config.py` |
| Privacy tests (Git ignore and tracking rules) | `tests/test_privacy.py` |

## Stage 1: completed work

### Downloads

- Four official 7(a) CSVs downloaded from the verified SBA URLs in [configs/sba_7a.toml](../configs/sba_7a.toml) with `python -m sme_credit.acquire`.
- Total 909,017,482 bytes. Each file matched the server's Content-Length and was made read-only. The originals were not modified.
- SHA-256 checksums and download timestamps: [data/raw/README.md](../data/raw/README.md). Manifest: `data/raw/download_manifest.json` (gitignored).
- Resume with HTTP Range, retries with backoff, `.part` files until verified, no overwrite. Tested offline in `tests/test_acquire.py` against a local server.

### Full-data audit

- `python -m sme_credit.audit` reads in 100,000-row chunks. Peak chunk memory about 241 MB; run time about 65 seconds.
- A full in-memory load was estimated at about 4.4 GiB. The machine has 15 GiB total, so processing is chunked.
- Output: `data/interim/audit/sba_7a_audit.json` (gitignored, aggregates only). Results: [docs/data_dictionary.md](data_dictionary.md), section "MEASURED (full audit)".

Key measured results:

- **Rows:** 1,976,761. All four headers match the official 42-column list.
- **Loan identifier:** none. `LoanNr_ChkDgt` is absent from all four headers.
- **Duplicates:** 1,923 exact duplicate rows.
- **Cross-file overlap:** 0 identical rows.
- **Dates:** 0 invalid formats. 988 disbursements before approval; 637 paid-in-full dates before disbursement.
- **Paid-in-full dates:** 97.5% on month-ends; 277,277 on two 2005 dates (172,240 on 2005-07-31, 105,037 on 2005-05-31). Treated as a data-quality concern.
- **Status:** PIF 1,189,078; EXEMPT 298,239; CANCLD 245,627; CHGOFF 222,294; COMMIT 21,523.

### De-identified working dataset

- `python -m sme_credit.deidentify` writes `data/interim/sba_7a_deidentified.csv.gz` (gitignored), with a sidecar summary.
- Dropped: `BorrName`, `BorrStreet`, `BorrCity`, `BorrZip`, and `FranchiseName` (a business name, dropped in this step).
- `LoanStatus` `P I F` normalised to `PIF`; `Program` padding removed.
- Technical row reference: `(source_file, source_row)`. It is unique (tested). It is not a loan identifier and must not be used to link records over time.
- Row check: 1,976,761 in and out. 39 columns out.

### Loan identifiers

- `LoanNr_ChkDgt`: absent from all four 7(a) headers and from the official dictionary.
- No other column identifies a loan or a borrower. The two `*Number` bank columns are lender regulator IDs.
- Whether `LoanNr_ChkDgt` exists in other SBA releases: NOT VERIFIED.
- **Decision:** no constructed loan key is built or claimed. Only the technical row reference above exists.

## Stage 2 work (in progress): target, duplicates, features, validation protocol

- Target: five-year charge-off classification (approved). Definitions, exclusions and impacts: [docs/modelling_design.md](modelling_design.md), section A. The five-year horizon and the maturity limits are modelling assumptions. The cut-off is verified per cohort (26 cohorts, all within the cut-off).
- Duplicates: classified, not assumed. `python -m sme_credit.duplicates` writes `data/interim/duplicates/` (gitignored). The counts reconcile with the audit: 1,923 exact source duplicates, 2,450 retained-field matches (527 of them only after identifier removal), 9,389 quasi-key repeats. Only the 426 exact source duplicates in the primary population are removed. Effect on the primary rate: +0.003 points.
- Features: 45-row matrix in [docs/feature_availability.md](feature_availability.md). Twelve baseline candidates. Interest-rate fields excluded from the primary baseline (blank before FY2010). NAICS sector kept as a candidate with an explicit `unknown` level, which proxies the pre-2001 period. Franchise status keeps an explicit `unknown` category.
- Modelling sample: `python -m sme_credit.sample` writes `data/processed/sba_7a_modelling_sample.csv.gz` (1,203,363 rows, gitignored), with a manifest holding the specification, input and output hashes, counts, maturity verdicts, cohort horizon checks, missingness by approval year and Wilson intervals.
- Scripts in order: `deidentify`, `duplicates`, `labels` (scenarios), `sample`.

No model has been fitted. The post-2009 interest-rate sensitivity is designed, not run.

## Measured results (2026-12-14)

- `uv run --locked pytest -q`: **101 passed**, exit 0. By file: acquire 12, audit 7, config 4, data docs 12, de-identification 5, duplicates 5, labels 22, privacy 22, sample 11, smoke 1.
- `uv run --locked ruff check .`: **All checks passed!**
- `uv run --locked ruff format --check .`: **29 files already formatted.**
- `uv lock --check`: **exit 0.**

## Privacy checks

- Git ignores every raw file, the download manifest, the de-identified dataset, the labels summary and the audit JSON. Ignore rules are covered in `tests/test_privacy.py`.
- `git ls-files data` lists only the three README files.
- No borrower name, street, city, ZIP or business name is printed, stored in the repository, or written to an output. Outputs are counts only. Tests check that sentinel names never appear.
- Scratch copies containing borrower-level bytes (the first and last 16 KB of each raw file) were **deleted** on approval. The raw files are unchanged (sizes and SHA-256 match the manifest).
- Other scratch files remain outside the repository (session scratch folder): HTML and XLSX copies of public SBA pages, helper scripts and audit logs. These contain no borrower values.

## Known limitations

- `random_seed` is loaded and tested, but no code applies it yet. Splits and model fitting will need it.
- The 2005 PIF batch cannot be explained from the data. Excluding it is not a neutral sensitivity (default rate 9.96% to 12.47%).
- Rejected applicants are absent. Only performance of approved loans can be studied.
- The default-rate drop between FY2008 and FY2011 (21.8% to 3.8%) is NOT VERIFIED as a policy or reporting effect.
- The licence reading ("U.S. Government Works") is an assumption; see [data/raw/README.md](../data/raw/README.md).
- Full list: [docs/limitations.md](limitations.md).

## Commits

- **Commit A** (project foundation): created, `e8f63b0 chore: add Ruff, configuration loader and privacy tests`. Six files. Verified alone: 27 tests pass, Ruff clean. Staged contents checked for personal data, raw data, temporary files and unrelated changes before committing.
- **Commit B** (SBA acquisition, audit and modelling protocol): see the commit log for its hash. It depends on commit A.

Nothing has been pushed.

## Next steps (not started)

1. Review commit B (sample, duplicate provenance and protocol). Commit A is done.
2. Stage 2 exploratory analysis of the twelve baseline candidates, starting with the field-level verification items in [docs/feature_availability.md](feature_availability.md).
3. Stage 3 baseline (logistic regression), on the approved windows, once the maturity limits and the baseline list are approved.
