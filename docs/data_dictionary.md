# Data dictionary: SBA 7(a) FOIA data

Status labels used in this document:

- **OFFICIAL DEFINITION**: the wording comes from the SBA's own data dictionary (source below). It has not been checked against a full data file.
- **OBSERVED (sample)**: seen in the 279 records retrieved by HTTP range requests (see "How the sample was taken"). This is evidence about those records only. It is not a full-file result and is not representative of the whole file.
- **NOT VERIFIED**: not confirmed by the official dictionary or by a full-file check.
- **ABSENT FROM OFFICIAL DICTIONARY**: a field the project planned to use that the official dictionary does not list.
- **CONFLICT**: the official dictionary and the observed CSV values disagree.

The four full 7(a) CSVs have been downloaded and audited. The **MEASURED (full audit)** section below holds full-file results. Nothing in this document is a modelling result.

## Sources

| Source | Used for | Retrieved | Reference |
|---|---|---|---|
| SBA open data dataset page, "7(a) & 504 FOIA" | Resource list, publisher, licence field, dates | 2026-12-14 | https://data.sba.gov/dataset/7a-504-foia |
| SBA data dictionary (Excel, sheets "7(a) Data Dictionary" and "504 Data Dictionary") | All OFFICIAL DEFINITION entries | 2026-12-14 | https://data.sba.gov/sites/default/files/uploaded_resources/7a_504_foia_data_dictionary.xlsx |
| The four 7(a) CSV files, bytes 0–16383 and the final 16383 bytes of each | Header, OBSERVED (sample) entries | 2026-12-14 | Resource URLs in [data/raw/README.md](../data/raw/README.md) |

The dictionary was checked twice; both downloads have SHA-256 `777ba97a6f92e325f79905610816cb59d41f1971cd964c54dc30ef02730a3941`. The workbook has no hidden sheets and no cell comments. Sample bytes were kept in a scratch folder outside the repository because they contain borrower names and addresses. They must not be committed.

Third-party descriptions were not used for any definition in this file.

## How the sample was taken

For each of the four 7(a) files:

1. The first 16,384 bytes were fetched (header plus the earliest records).
2. The final 16,383 bytes were fetched (the latest records).
3. The partial record at the start of the tail chunk and the partial record at the end of the head chunk were discarded.

That gives **279 complete records** (head and tail blocks, 33 to 37 records each). Because the files are sorted by approval date, the sample holds only the earliest and latest approvals of each file. **It is not a random sample and says nothing about the middle of any file.**

No borrower names, street addresses or ZIP codes were printed or stored in the repository.

## Scope of this project

We use the **7(a)** programme only. The 504 programme has different fields, different status codes and a different guarantee structure. It is documented in the appendix and is out of scope for the default model.

## CSV header (OBSERVED, all four files)

- Each file has **42 columns**. The header lines are byte-identical across the four files.
- The column names and their order **match the official 7(a) list exactly**.
- Each file's header line is UTF-8, has no byte-order mark, and ends in LF (no CR). The header field names are double-quoted. Quoting in data rows was not checked beyond the sample.

## Identifiers

| Question | Finding | Status |
|---|---|---|
| Is there a loan number column? | **No.** No column in any of the four headers contains a loan number. The only header name containing "Loan" is `LoanStatus`. | OBSERVED (sample header) |
| `LoanNr_ChkDgt` | **Not present** in any of the four headers, and not in the official dictionary. Whether it exists in another SBA release has **NOT VERIFIED** (no other release has been checked). | OBSERVED (header); NOT VERIFIED (other releases) |
| Columns with "Number" in the name | `BankFDICNumber` and `BankNCUANumber` are lender regulator IDs. They are not loan or borrower IDs. | OFFICIAL DEFINITION |
| Borrower identifier | **None.** Borrower fields are `BorrName`, `BorrStreet`, `BorrCity`, `BorrState`, `BorrZip`. | OBSERVED (header) |
| Uniqueness of rows per loan | **NOT VERIFIED.** Without a key, uniqueness cannot be tested in the sample. The 279 sampled records have no exact duplicate rows. | NOT VERIFIED |
| Stability of identifiers across files | **Not assessable**: there is no identifier to compare. | NOT VERIFIED |
| Overlap between the four files | In the sample, each file's approval dates fall in a fiscal-year window that does not overlap its neighbours (see the approval-date windows below). Full-file overlap is **NOT VERIFIED**. | OBSERVED (sample); NOT VERIFIED (full files) |

**Implication for the project:** any loan-level longitudinal analysis needs a key that the project constructs. Any such key must be checked for uniqueness on the full files. A key built from names or addresses would create a new privacy risk and is not recommended.

## Approval-date windows by file (OBSERVED, sample)

| File | Earliest ApprovalDate in sample | Latest ApprovalDate in sample | ApprovalFY observed |
|---|---|---|---|
| FY1991–FY1999 | 1990-10-01 | 1999-09-30 | 1991 to 1999 |
| FY2000–FY2009 | 1999-10-01 | 2009-09-30 | 2000 to 2009 |
| FY2010–FY2019 | 2009-10-01 | 2019-09-30 | 2010 to 2019 |
| FY2020–Present | 2019-10-01 | 2026-09-30 | 2020 to 2026 |

The boundaries are contiguous: each file starts the day after the previous file ends. This is consistent with the file names. Whether any loan appears in two files is **NOT VERIFIED**.

## 7(a) fields

The "Data check" column combines the official definition with what was observed. Types and date formats are covered in the next section.

| Field | OFFICIAL DEFINITION (paraphrase) | Role in the project | Privacy class | Data check |
|---|---|---|---|---|
| `AsOfDate` | "Date when the data was recorded". | Snapshot date | Low | OBSERVED (sample): `2026-09-30` in all 279 records. Its role as a censoring date is NOT VERIFIED. |
| `Program` | Whether the loan was approved under 7(a) or 504. | Filter | Low | **CONFLICT (minor)**: observed value is `" 7A"` (leading space) in all 279 records. |
| `LocationID` | SBA's unique lender ID code. | Lender analysis only | Institutional | OBSERVED (sample): blank in 2 of 279. |
| `GrossApproval` | "Total loan amount". | Exposure size | Low | OBSERVED (sample): decimal text such as `150000.0`. Currency is assumed to be USD and is NOT VERIFIED. |
| `SBAGuaranteedApproval` | "Amount of SBA's loan guaranty". | Guarantee share | Low | NOT VERIFIED (values not profiled) |
| `ApprovalDate` | "Date the loan was approved". | Time origin; temporal split key | Quasi-identifier | OBSERVED (sample): ISO `YYYY-MM-DD`; blank in 0 of 279. |
| `ApprovalFY` | "Fiscal year the loan was approved". | Alternative temporal key | Low | OBSERVED (sample): matches the approval-date windows above. The dictionary does not define the fiscal-year convention; the US federal fiscal year runs 1 October to 30 September. |
| `FirstDisbursementDate` | "Date of first loan disbursement (if available)". | Start of exposure time | Quasi-identifier | OBSERVED (sample): blank in 66 of 279, and **all 66 are `COMMIT` (36) or `CANCLD` (30)**. Populated for every other sampled record. |
| `ProcessingMethod` | "Specific processing method" (codes listed in the dictionary). | Segmentation | Low | **CONFLICT**: observed values are full labels, not codes. See the table below. |
| `InitialInterestRate` | "Total interest rate (base rate plus spread) at time loan was approved". | Pricing context; check for leakage | Low | OBSERVED (sample): blank in 108 of 279. Value format NOT VERIFIED. |
| `FixedorVariableInterestInd` | Fixed/variable indicator. | Pricing context | Low | OBSERVED (sample): `V` 143, `F` 28, blank 108. |
| `TermInMonths` | "Length of loan term". | Maturity | Low | OBSERVED (sample): stored as decimal text (`120.0`). The most frequent values are 12, 36, 60, 84, 120, 180, 240 and 300 (months). The full value set is NOT VERIFIED. |
| `NaicsCode` | NAICS code. | Sector risk | Low | OBSERVED (sample): 6 characters in 228 records, blank in 51. |
| `NaicsDescription` | NAICS description. | Label | Low | OBSERVED (sample): blank in the same 51 records as `NaicsCode`. |
| `FranchiseCode`, `FranchiseName` | Franchise code and name. | Flag only | Low to medium | OBSERVED (sample): blank in 259 of 279. |
| `ProjectState`, `ProjectCounty`, `CongressionalDistrict`, `SBADistrictOffice` | Location of the project. | Geographic risk | Quasi-identifier (with NAICS and dates) | NOT VERIFIED (values not profiled) |
| `BusinessType` | "Individual, Partnership, or Corporation". | Segmentation | Medium (individuals may be named) | OBSERVED (sample): `CORPORATION` 223, `INDIVIDUAL` 47, `PARTNERSHIP` 7, blank 2. |
| `BusinessAge` | "Categorical description of the age of the business". **The dictionary does not list categories.** | Core risk driver | Quasi-identifier | OBSERVED (sample): 9 distinct categories plus `Unanswered` and blank. See table below. The complete list is NOT VERIFIED. |
| `JobsSupported` | Jobs created plus retained, self-reported. SBA does not validate it. | Size proxy; possible post-approval leakage | Low | NOT VERIFIED (values not profiled; timing of the report not stated) |
| `LoanStatus` | Current status (see status table). | Outcome label | Low | **CONFLICT**: `PIF` in the dictionary, `P I F` (with spaces) in the CSV. See the status table. |
| `PaidInFullDate` | "Date loan was paid in full (if applicable)". | Repayment event time | Quasi-identifier | OBSERVED (sample): populated for exactly the 169 `P I F` records; blank in 110. |
| `ChargeOffDate` | "Date SBA charged off loan (if applicable)". | Default event time. **Observed proxy, not the economic default date.** | Quasi-identifier | OBSERVED (sample): populated for exactly the 18 `CHGOFF` records; blank in 261. |
| `GrossChargeOffAmount` | "Total loan balance charged off (includes guaranteed and non-guaranteed portion)". | Loss analysis (later stage) | Low | OBSERVED (sample): populated in all 279; the first five non-blank values are `0.0`. Values for `CHGOFF` records NOT VERIFIED. |
| `RevolverStatus` | "0=Term, 1=Revolver". | Product segmentation | Low | **CONFLICT**: observed values are `N` (236) and `Y` (43), not 0 and 1. |
| `CollateralInd` | Whether the lender reported collateral. | Covariate | Low | OBSERVED (sample): `Y` 131, `N` 112, blank 36. |
| `SoldSecMrktInd` | "Y" once sold, stays "Y". | Data-quality flag | Low | **CONFLICT (minor)**: the dictionary describes only `Y`. Observed: blank 210, `Y` 66, `N` 3. The meaning of `N` is NOT VERIFIED. |

### Borrower, lender and location fields (privacy)

| Field | OFFICIAL DEFINITION (paraphrase) | Privacy class | Recommended control |
|---|---|---|---|
| `BorrName` | Borrower name. | **Direct identifier.** For individuals (sole traders) this may be a personal name. | Drop at the raw-to-interim step. Never use as a feature, log or display. Never commit. |
| `BorrStreet` | Borrower street address. | **Direct identifier** | Drop at the raw-to-interim step. |
| `BorrCity`, `BorrZip` | Borrower city and ZIP code. | **Quasi-identifiers.** With dates and NAICS they can narrow a business to a few candidates. | Drop ZIP codes. Keep city only if a later stage justifies it. |
| `FranchiseName` | Franchise name (a business name). | **Direct identifier for a business.** | **Dropped** at de-identification (`src/sme_credit/deidentify.py`). `FranchiseCode` is kept as the franchise signal. |
| `BorrState` | Borrower state. | Low to medium | Keep for analysis; report state-level aggregates only. |
| `LocationID` | SBA's unique lender ID. | Institutional (a lender, not a borrower) | Exclude from features by default. |
| `BankName`, `BankStreet`, `BankCity`, `BankState`, `BankZip`, `BankFDICNumber`, `BankNCUANumber` | Lender name, address and regulator IDs. | Institutional | Exclude from features by default. Do not use to identify a borrower. |

Notes:

- The dictionary and the CSV both contain no borrower ID. Do not link loans to the same business by name or address.
- The release is a FOIA release. The dictionary says some statuses are withheld under FOIA Exemption 4 (see `EXEMPT`). Do not infer withheld values.

## Date formats and consistency (OBSERVED, sample)

Across the 279 records:

- All dates are ISO `YYYY-MM-DD`. Missing dates are empty fields.
- Disbursement is never before approval.
- Charge-off is never before disbursement, and paid-in-full is never before disbursement.
- No record has both a charge-off date and a paid-in-full date.
- `CANCLD`, `EXEMPT` and `COMMIT` records never carry a charge-off or paid-in-full date.
- Zero violations were found for any of these rules. **This is 279 records, not the full files.** Full-file rates are NOT VERIFIED.

## LoanStatus codes

Meanings are copied from the official dictionary unless marked. Counts are OBSERVED (sample).

| Code in dictionary | Code in CSV (observed) | OFFICIAL DEFINITION | Count in sample | Interpretation (**assumption**) |
|---|---|---|---|---|
| `PIF` | **`P I F`** (with spaces) | "Paid In Full" | 169 | Repayment. Dated by `PaidInFullDate`. |
| `CHGOFF` | `CHGOFF` | "Charged Off" | 18 | Default proxy. Dated by `ChargeOffDate`. |
| `CANCLD` | `CANCLD` | "Cancelled" | 30 | Cancelled. **No cancellation date exists.** |
| `EXEMPT` | `EXEMPT` | "The status of loans that have been disbursed but have not been cancelled, paid in full, or charged off are exempt from disclosure under FOIA Exemption 4" | 26 | Probably a disbursed, unresolved loan whose outcome is withheld. The dictionary does not say "open". **No exit date.** |
| `COMMIT` | `COMMIT` | "Undisbursed" | 36 | Approved, not disbursed. No exposure until disbursement. |

The 504 sheet uses `NOT FUNDED` for undisbursed loans and `CLOSED` for a status "no longer in use". Out of scope.

**Action for the pipeline:** normalise `P I F` to `PIF` in the interim layer, and record the normalisation here.

## ProcessingMethod (OBSERVED labels, sample)

The dictionary lists **codes** (for example `7AG`, `PLP`, `SBX`). The CSV stores **labels**. Observed in the sample:

| Observed label | Count |
|---|---|
| Preferred Lenders Program | 112 |
| SBA Express Program | 75 |
| 7a General | 54 |
| Certified Lenders Program | 11 |
| Community Express | 8 |
| Patriot Express Loans | 8 |
| Low Documentation Program | 6 |
| 7a with EWCP | 3 |
| Small Asset Base Line of Credit (CAPLine) | 1 |
| International Trade Loans | 1 |

Four of these labels (`Certified Lenders Program`, `Community Express`, `Patriot Express Loans`, `Low Documentation Program`) are not in the dictionary's list. The mapping from labels to codes is NOT VERIFIED. The SOP 50 10 5 rules were not read.

## BusinessAge categories (OBSERVED, sample)

| Observed value | Count |
|---|---|
| Less than 4 years old but at least 3 | 95 |
| Existing or more than 2 years old | 48 |
| Existing, 5 or more years | 32 |
| New, Less than 1 Year old | 30 |
| Startup, Loan Funds will Open Business | 29 |
| Unanswered | 16 |
| Change of Ownership | 16 |
| New Business or 2 years or less | 9 |
| Less than 5 years old but at least 4 | 3 |
| (blank) | 1 |

The complete category list needs the full files and is NOT VERIFIED.

## MEASURED (full audit), 1,976,761 rows

Source: `data/interim/audit/sba_7a_audit.json`, produced by `python -m sme_credit.audit` on the four verified downloads (see [data/raw/README.md](../data/raw/README.md)). Counts are exact unless marked otherwise. Borrower values were never counted or printed.

### Rows, schema and coverage

| File | Rows | Approval years | Header matches official list |
|---|---|---|---|
| FY1991–FY1999 | 337,033 | 1990–1999 | yes |
| FY2000–FY2009 | 690,333 | 1999–2009 | yes |
| FY2010–FY2019 | 545,751 | 2009–2019 | yes |
| FY2020–Present | 403,644 | 2019–2026 | yes |

Approval dates run from 1990 to 2026-09-30 (the latest approval date recorded). Approvals per calendar year: about 4,000 in 1990, rising to roughly 40,000–100,000 a year from 1994, and 39,000–76,000 a year from 2019 to 2026. Charge-off and paid-in-full dates occur from 1991 onwards. By calendar year of the event, charge-offs peak in 2010 (32,463) and paid-in-full dates peak in 2005 (298,886).

### Loan identifier and duplicates

- **No loan identifier.** No column contains a loan number. `LoanNr_ChkDgt` is absent from all four headers. The only header containing "loan" is `LoanStatus`. The bank fields `BankFDICNumber` and `BankNCUANumber` are lender regulator IDs.
- **No borrower identifier.** Borrower fields are name, street, city, state and ZIP.
- **Exact duplicate rows** (identical in all 42 fields): **1,923** (0.097%). Per file: 113, 278, 1,136, 396.
- **Quasi-key repeats** (same approval date, amount, term, NAICS, state, lender and business type as an earlier row): 9,389 rows beyond the first in their group. The largest group has 20 rows. This is a diagnostic only. It is not an identifier, because unrelated loans can share these values.
- **Whether exact duplicates are repeated records or distinct loans:** NOT VERIFIED. Identical content in 42 fields, including dates and amounts, makes repeated records likely.

**Identifier conclusion:** the file has no usable loan key. A key would have to be constructed. Any construction must be shown unique on the full data before use, and must not rely on names or addresses.

### Cross-file overlap

- Identical rows shared between any pair of files: **0**.
- Shared quasi-key values between any pair of files: **0**.
- This is expected because each file covers a disjoint approval-date window. It does not prove that no loan appears under two windows, because there is no key to test that.

### Missingness (full files)

| Field | Blank | Share |
|---|---|---|
| `NaicsCode`, `NaicsDescription` | 203,850 / 203,852 | 10.3% |
| `FirstDisbursementDate` | 268,945 | 13.6% |
| `PaidInFullDate` | 787,682 | 39.9% (all non-PIF rows, less one non-PIF row that has a date; see below) |
| `ChargeOffDate` | 1,754,531 | 88.8% (all 1,754,467 non-CHGOFF rows, plus 64 CHGOFF rows; see below) |
| `InitialInterestRate`, `FixedorVariableInterestInd` | 990,741 / 990,740 | 50.1% |
| `SoldSecMrktInd` | 1,483,277 | 75.0% |
| `FranchiseCode`, `FranchiseName` | 1,819,290 / 1,819,572 | 92.0% |
| `BankNCUANumber` | 1,935,656 | 97.9% |
| `BankFDICNumber` | 197,018 | 10.0% |
| `BusinessType`, `BusinessAge` | 4,569 / 2,136 | 0.2% / 0.1% |
| `CollateralInd` | 18,444 | 0.9% |
| `CongressionalDistrict` | 3,409 | 0.2% |
| `BorrState`, `ProjectState` | 5 each | <0.01% |
| `JobsSupported` | 63 | <0.01% |
| `AsOfDate`, `ApprovalDate`, `ApprovalFY`, `GrossApproval` | 0 | 0% |

Blank `FirstDisbursementDate` by status: `CANCLD` 245,627, `COMMIT` 21,523 (expected, never disbursed), **`PIF` 1,651, `CHGOFF` 142, `EXEMPT` 2 (disbursed-status loans with no disbursement date: 1,795, a gap)**.

### Status distribution

| Status | Rows | Share |
|---|---|---|
| `PIF` (CSV `P I F`) | 1,189,078 | 60.1% |
| `EXEMPT` | 298,239 | 15.1% |
| `CANCLD` | 245,627 | 12.4% |
| `CHGOFF` | 222,294 | 11.2% |
| `COMMIT` | 21,523 | 1.1% |

Status by approval year (counts, from a dedicated pass): `EXEMPT` is almost absent before 2010 (under 700 per approval year through 2009), then grows to 40,818 (2023), 56,868 (2024) and 51,008 (2025). `COMMIT` appears only from 2018. `CHGOFF` peaks at 31,733 in approval year 2007. The pattern fits the reading that `EXEMPT` marks loans not yet resolved. That reading is an **assumption**, not a verified definition.

### Status and date consistency (full files)

- Paid-in-full date is populated for exactly the `PIF` rows, apart from **1** row with a paid-in-full date and no `PIF` status (in FY2020–Present).
- Charge-off date is populated for exactly the `CHGOFF` rows, apart from **64** `CHGOFF` rows with no charge-off date.
- **Exit dates on `CANCLD`, `EXEMPT` or `COMMIT`: 1** row (FY2020–Present).
- **Disbursement date on `COMMIT`: 0.**

### Date validity and ordering (full files)

| Rule | Rows violating |
|---|---|
| Disbursement before approval | **988** (see below) |
| Paid-in-full before disbursement | **637** (611 in FY2000–FY2009) |
| Charge-off before disbursement | **4** |
| Paid-in-full before approval | 6 |
| Charge-off before approval | 0 |
| Charge-off dated after `AsOfDate` | 21 |
| Disbursement dated after `AsOfDate` | 6 |
| Approval after `AsOfDate` | 0 |
| Dates that fail `YYYY-MM-DD` parsing | 0 |
| Paid-in-full and charge-off both present | 0 |
| `ApprovalFY` inconsistent with `ApprovalDate` | 0 |

Disbursement-minus-approval lag, days (non-negative cases, 1,706,828 rows): median 35, 90th percentile 161, 99th percentile 738. The 988 negative cases: 837 are 30 days or fewer early, 135 are 31 to 365 days early, and 16 are more than 365 days early. Possible reasons (not verified): approval recorded after disbursement, or date-entry errors.

### Event timing (full files, days from disbursement)

| Event | Rows | Median | 90th pct | 99th pct |
|---|---|---|---|---|
| Charge-off | 222,076 | 1,480 | 3,076 | 5,283 |
| Paid-in-full | 1,186,721 | 2,039 | 4,001 | 6,178 |

**Paid-in-full dates are clustered (MEASURED):** 97.5% of paid-in-full dates fall on a month-end (1,159,334 of 1,189,079). Two dates hold 277,277 records: **2005-07-31 (172,240)** and **2005-05-31 (105,037)**. The next largest date has 8,298 records. Paid-in-full dates per calendar year: 298,886 in 2005, against 49,446 in 2006. This looks like bulk recording, a migration, or a batch update rather than the actual payoff date. The cause is NOT VERIFIED. The paid-in-full timing is therefore unreliable for survival modelling until this is resolved.

**Charge-off dates are not clustered:** 3.5% are month-end. The most frequent date is 2010-03-13 (658 records), which is small by comparison.

### Amounts and other numeric checks

- `GrossApproval`: 1,976,761 values, none invalid. Three rows are zero or negative (two are zero; one is -120,000). Range: −120,000 to 5,000,000.
- `SBAGuaranteedApproval`: none invalid. Range −96,000 to 4,500,000. The negative values have not been counted separately.
- `GrossChargeOffAmount`: none invalid. Range 0 to 4,706,181.
- `TermInMonths` is stored as decimal text (for example `120.0`). The most frequent values are 12, 36, 60, 84, 120, 180, 240 and 300.

### Categories (full files)

- `ProcessingMethod`: stored as **labels, not codes**. Top labels: SBA Express Program 802,609; Preferred Lenders Program 621,031; 7a General 223,734; Low Documentation Program 144,757; Certified Lenders Program 57,575; Community Express 44,943; Small Loan Advantage Initiative 31,522; and others. Several labels are not in the dictionary's code list. The label-to-code mapping is NOT VERIFIED.
- `BusinessAge`: full category list is in the audit output (`categorical_counts`). It includes "Unanswered" and "Change of Ownership".
- `Program`: stored as ` 7A` (padded). Normalised in the interim dataset.
- `RevolverStatus`: `N`/`Y` in the CSV, not `0`/`1` as the dictionary says.

### Memory and processing

- Measured: one 100,000-row chunk takes about 238 to 241 MB in memory. A full in-memory load would need about 4.4 GiB for the text-typed frame before parsing overhead. The machine has 15 GiB, of which 7.6 GiB was available at audit time, so a full load was rejected. All processing is chunked.
- The full audit took 62 to 66 seconds.

### Remaining unresolved questions

1. Whether exact duplicates (1,923 rows) are repeated records or distinct loans.
2. The cause of the 2005 paid-in-full batch, and whether charge-off dates have similar batch problems.
3. The 1,795 disbursed-status rows with no disbursement date. **Measured:** using approval date as the origin for them changes the primary 5-year default rate by 0.004 percentage points (9.9554% to 9.9510%), so the choice is immaterial here.
4. The 988 disbursements dated before approval. **Measured:** excluding them changes the rate by under 0.01 points. The 637 paid-in-full dates before disbursement do not affect the primary label, which does not use PIF dates.
5. The meaning of `EXEMPT`. The dictionary defines it as disbursed loans not cancelled, paid in full or charged off, with the outcome withheld under FOIA Exemption 4. The primary target treats it as withheld, not as a non-default, and reports bounds ([docs/modelling_design.md](modelling_design.md)).
6. Whether `AsOfDate` is the censoring date. The primary target assumes it is the observation cut-off, so a loan is labelled only when its five-year window ends on or before it. This is a stated assumption.
7. A constructed loan key. **Decided:** no genuine loan key is built or claimed. The only row reference is the technical pair `(source_file, source_row)`, unique by test. It must not be used to link records over time or to infer borrower identity.

### Label-stage measurements (Measured, `python -m sme_credit.labels`)

Primary 5-year target over 1,976,761 rows: included 1,371,172; default 136,505 (9.96%); repaid and no default 1,234,667; excluded: not exposed 267,150, horizon incomplete 252,202, outcome withheld (`EXEMPT`) 84,377, no start date 1,795, charge-off anomalies 65. Full scenario and window tables are in [docs/modelling_design.md](modelling_design.md).

Duplicates (Measured, `data/interim/duplicates/duplicate_summary.json`): 1,923 rows are identical in all 42 raw fields (the audit count, reconciled). 2,450 rows are identical in every retained field after de-identification, which is 1,923 plus 527 rows that match only after the dropped borrower or franchise fields are removed. Only the 1,923 exact source duplicates are candidates for removal. In the modelling sample, 341 are removed (later copies inside the windows); 426 later copies fall in the labels-included population across all approval years, and 85 of those lie outside the windows. The 527 are kept and flagged, because a retained-field match does not show the same loan.

Disbursement lags: 1,586 loans have a first disbursement more than five years after approval, and 45 more than ten years (maximum 9,132 days). Cause NOT VERIFIED.

## Fields planned but absent from the official dictionary

| Planned concept | Status |
|---|---|
| Loan identifier (unique key) | **ABSENT FROM OFFICIAL DICTIONARY and from all four CSV headers.** Construction of a key is an open design question. |
| Borrower identifier | **ABSENT** from both. Only `BorrName`, which is a privacy risk. |
| Recovery amount | **ABSENT** from the dictionary. `GrossChargeOffAmount` is the charged-off balance, not a recovery. |
| Cancellation date | **ABSENT** from the dictionary and the headers. Affects `CANCLD` timing. |
| Exit date for `EXEMPT` loans | **ABSENT** from the dictionary and the headers. |
| `LoanNr_ChkDgt` | **ABSENT** from all four 7(a) headers (see Identifiers). |

## Survival-analysis implications

Supported, as definitions and as sample observations:

- **Discrete-time hazard model:** time origin `FirstDisbursementDate` (or `ApprovalDate`); event times `ChargeOffDate` and `PaidInFullDate`. Both have dated definitions, and the sample shows them populated exactly for their status codes.
- **Competing risks, charge-off versus repayment:** structurally supported. Both events are dated in the sample.

Not supported:

- **Cancellation as a competing event:** no date.
- **`EXEMPT` loans as censored or at risk:** depends on `AsOfDate` (NOT VERIFIED).
- **`COMMIT` loans:** excluded from exposure until disbursement.
- **Any claim that `ChargeOffDate` equals the economic default date.**
- **A monthly loan panel as observed data.** Each sampled record shows one status and one set of dates, with one `AsOfDate` value. The files contain no status history. A monthly panel would be **constructed** from the event dates, and the construction would rest on assumptions that are not yet verified (one row per loan, accurate dates, and a censoring rule for open loans).

## Rules that apply to every field

- Use only information available at approval time as model inputs. Fields recorded after approval (`LoanStatus`, `ChargeOffDate`, `PaidInFullDate`, `GrossChargeOffAmount`, and possibly `JobsSupported`) must not be used as predictors. Using them is a leakage error.
- Keep raw names unchanged in the raw layer. Rename only in the interim or processed layer, and record each rename here.
- Drop direct identifiers (`BorrName`, `BorrStreet`, `BorrZip`) before any interim file is written. Enforce this with a test once the interim layer exists.
- Record each new definition with its source and date.

## Appendix: 504 field differences (reference only)

The 504 sheet has these fields that the 7(a) sheet does not: `CDC_Name`, `CDC_Street`, `CDC_City`, `CDC_State`, `CDC_Zip`, `ThirdPartyLender_Name`, `ThirdPartyLender_City`, `ThirdPartyLender_State`, `ThirdPartyDollars`.

The 504 sheet does **not** have these 7(a) fields: `BankName` and the other `Bank*` fields, `SBAGuaranteedApproval`, `InitialInterestRate`, `FixedorVariableInterestInd`, `RevolverStatus` and `SoldSecMrktInd`.

`GrossChargeOffAmount` appears in both sheets, with different definitions: 7(a) includes the guaranteed and non-guaranteed portions; 504 is the "Total SBA/CDC loan balance charged off".
