# Feature availability matrix

Status: **hypothesis, not verified.** Every "available at approval" statement below is a hypothesis
drawn from the field definitions in the SBA data dictionary. No SBA document has yet confirmed when
each field is recorded. Fields are verified one by one in Stage 2, and any field whose timing cannot
be confirmed is excluded.

Rule applied: **a field is a candidate only if the dictionary definition places it at or before the
approval decision.** Performance is not a criterion. A field is not included because it improves a
model. Missingness and leakage are recorded for every field.

Measured missingness: full files (1,976,761 rows) from the audit, and the modelling sample (1,203,239
rows, windows FY1991–FY2016, after exact duplicates are removed). Sources: [data_dictionary.md](data_dictionary.md),
`data/interim/audit/sba_7a_audit.json`, `data/processed/sba_7a_modelling_sample.manifest.json`.

Decision codes: **IN** = baseline predictor; **OUT-LEAK** = excluded, post-approval or outcome;
**OUT-POLICY** = excluded by a stated policy (lender fields, identifiers); **OUT-EVIDENCE** = excluded
because the data do not support it; **OUT-PRIVACY** = dropped at de-identification; **SPLIT** = used
for splitting only; **TECH** = technical reference, never a predictor.

| # | Field | Meaning (dictionary paraphrase) | Evidence for availability at approval | Potential leakage | Missingness (full / sample) | Decision | Reason |
|---|---|---|---|---|---|---|---|
| 1 | `AsOfDate` | Date the data were recorded | Snapshot, not a loan event. One value (30 Sep 2026) in every row. | Future-dated relative to every loan; not known at approval. | 0% / 0% | OUT-POLICY | Used only as the observation cut-off in label construction. |
| 2 | `Program` | 7(a) or 504 programme | Constant (` 7A`) in the 7(a) files. | None. | 0% / 0% | OUT-POLICY | Constant; the study is 7(a) only. |
| 3 | `LocationID` | SBA lender identifier | Lender attribute, known at approval. | Identifies the lender, not the borrower. Lender effects need a separate design. | 0.11% / n.a. | OUT-POLICY | Approved scope: lender fields excluded from the baseline. |
| 4 | `BorrName` | Borrower name | Known at approval. | **Direct identifier.** | 0% / n.a. | OUT-PRIVACY | Dropped at de-identification. Never a feature. |
| 5 | `BorrStreet` | Borrower street address | Known at approval. | **Direct identifier.** | 0% / n.a. | OUT-PRIVACY | Dropped at de-identification. |
| 6 | `BorrCity` | Borrower city | Known at approval. | Quasi-identifier. | 0% / n.a. | OUT-PRIVACY | Dropped at de-identification. |
| 7 | `BorrState` | Borrower state | Known at approval (business location). | Low. | 5 rows / 3 rows | IN | Available at approval, low missingness, low privacy risk at state level. |
| 8 | `BorrZip` | Borrower ZIP code | Known at approval. | Quasi-identifier. | 0% / n.a. | OUT-PRIVACY | Dropped at de-identification. |
| 9 | `BankName` | Lender name | Lender attribute. | Institutional; lender effects. | 0.11% / n.a. | OUT-POLICY | Approved scope: `Bank*` fields excluded from the baseline. |
| 10 | `BankFDICNumber` | Lender FDIC certificate number | Lender attribute. | Institutional. | 9.97% / n.a. | OUT-POLICY | As row 9. |
| 11 | `BankNCUANumber` | Lender NCUA number | Lender attribute. | Institutional. | 97.92% / n.a. | OUT-POLICY | As row 9. Also mostly blank. |
| 12 | `BankStreet` | Lender street | Lender attribute. | Institutional. | 0.11% / n.a. | OUT-POLICY | As row 9. |
| 13 | `BankCity` | Lender city | Lender attribute. | Institutional. | 0.11% / n.a. | OUT-POLICY | As row 9. |
| 14 | `BankState` | Lender state | Lender attribute. | Institutional. | 0.11% / n.a. | OUT-POLICY | As row 9. |
| 15 | `BankZip` | Lender ZIP | Lender attribute. | Institutional. | 0.11% / n.a. | OUT-POLICY | As row 9. |
| 16 | `GrossApproval` | Gross approved loan amount | Approval amount, set at approval. | Low. Could change if the loan is later amended (**NOT VERIFIED**). | 0% / 0% | IN | Set at approval; no missingness. |
| 17 | `SBAGuaranteedApproval` | SBA-guaranteed amount | Set at approval. | Same amendment question as row 16 (**NOT VERIFIED**). | 0% / 0% | IN | Set at approval; no missingness. |
| 18 | `ApprovalDate` | Date of approval | The decision date itself. | None as a fact, but its trend is confounded with the policy cycle. | 0% / 0% | SPLIT | Defines the temporal folds. Not a predictor: time trends are handled by the split. |
| 19 | `ApprovalFY` | Fiscal year of approval | Derived from the approval date. | As row 18. | 0% / 0% | SPLIT | Defines the temporal folds. |
| 20 | `FirstDisbursementDate` | First disbursement date | Recorded when money is disbursed, after approval. | **Post-approval.** Disbursement can lag approval by years (see limitations). | 13.61% / 0% (in sample) | OUT-LEAK | Used only as the origin of the five-year window. Not a predictor. |
| 21 | `ProcessingMethod` | Processing route (for example SBA Express) | Set when the loan is processed, at approval. Stored as labels. | Low. Label-to-code mapping NOT VERIFIED. | 0% / 0% | IN | Describes the approval route. Known at approval by definition. |
| 22 | `InitialInterestRate` | Interest rate at origination | Set at origination. | Timing relative to approval NOT VERIFIED. | 50.12% / **100% for FY1991–FY2008; 11.3% for FY2009; 0% from FY2010** | OUT-EVIDENCE (primary); post-2009 sensitivity planned | Blank for every loan approved before FY2009. It cannot be used in the development window, and its presence marks the era. See the post-2009 sensitivity in modelling_design.md. |
| 23 | `FixedorVariableInterestInd` | Fixed or variable rate | Set at origination. | As row 22. | 50.12% / **100% in FY1991–FY2008** | OUT-EVIDENCE | Same blank pattern as row 22. |
| 24 | `TermInMonths` | Loan term in months | Set at approval. | **High (found in Stage 3).** | 0% / 0% | **OUT (Stage 3)** | Originally IN. Stage 3 found the recorded term leaks the outcome (91% of defaulted loans have a non-whole-year term against 15–23% of others; one-feature validation ROC-AUC 0.927). Excluded from all Stage 3+ models; see limitations item 27. |
| 25 | `NaicsCode` | Industry code (NAICS) | Business industry, known at approval. | Low. | 10.31% / see row 26 | IN (as `NaicsSector`) | Used as the two-digit sector, which is less sparse. |
| 26 | `NaicsSector` | Derived: first two digits of `NaicsCode`. Blank becomes an explicit `unknown` level. | Derived from row 25. | **Era proxy.** `unknown` is 53.4% of FY1991–2000 sample rows and 0.008% of FY2001+ rows (99.96% of all `unknown` rows are FY1991–2000). | n.a. / 14.59% of sample rows (`unknown`) | IN (candidate, with `unknown` level; evaluated with and without) | Sector is a candidate because it describes the business. The `unknown` level is almost a period indicator, so it cannot be read as an industry effect. |
| 27 | `NaicsDescription` | Industry name | Duplicates row 25. | None. | 10.31% / n.a. | OUT-POLICY | Redundant with `NaicsCode`. |
| 28 | `FranchiseCode` → `FranchiseStatus` | Franchise code. Derived `FranchiseStatus` is `coded` (present) or `unknown` (blank). | Franchise status, known at approval (dictionary). | Low. | 92.03% blank / 93.7% (`unknown`) in sample | IN (as `FranchiseStatus`: `coded` or `unknown`) | Blank is never read as "not franchised". That reading is **NOT VERIFIED**, so blank keeps its own `unknown` level. |
| 29 | `FranchiseName` | Franchise name | Business name. | **Direct identifier for a business.** | 92.05% / n.a. | OUT-PRIVACY | Dropped at de-identification. |
| 30 | `ProjectCounty` | County of project | Known at approval. | High cardinality. | 0.03% / n.a. | OUT-POLICY | Deferred: too many levels for a first baseline. Candidate later. |
| 31 | `ProjectState` | State of project | Known at approval. | Low. | 5 rows / 3 rows | IN | Known at approval, low missingness. |
| 32 | `SBADistrictOffice` | SBA district office | Administrative assignment. | Overlaps with state. | 0% / n.a. | OUT-POLICY | Deferred: administrative, overlaps with `ProjectState`. |
| 33 | `CongressionalDistrict` | Congressional district | Known at approval. | High cardinality; boundaries change over time. | 0.17% / n.a. | OUT-POLICY | Deferred: boundary changes make it unstable across cohorts. |
| 34 | `BusinessType` | Legal form of the business | Known at approval. | Low. | 0.23% / 0.32% | IN | Known at approval, low missingness. |
| 35 | `BusinessAge` | Age category of the business | Known at approval, including `Unanswered`. | Low. Category list NOT VERIFIED against the dictionary. | 0.11% / 0.04% | IN | Known at approval. `Unanswered` kept as its own level. |
| 36 | `LoanStatus` | Current status (PIF, CHGOFF, CANCLD, EXEMPT, COMMIT) | Outcome. | **Outcome.** | 0% / n.a. | OUT-LEAK | Defines the target. |
| 37 | `PaidInFullDate` | Date of full repayment | Outcome timing. | **Outcome.** Affected by the 2005 batch. | 39.85% / n.a. | OUT-LEAK | Not used by the primary label. |
| 38 | `ChargeOffDate` | Date of recorded charge-off | Outcome timing. | **Outcome.** | 88.76% / n.a. | OUT-LEAK | Defines the target. Observed proxy for default. |
| 39 | `GrossChargeOffAmount` | Amount charged off | Outcome amount. | **Outcome.** | 0% / n.a. | OUT-LEAK | Known only after charge-off. |
| 40 | `RevolverStatus` | Term (N) or revolving (Y) | Product type, set at approval. | Low. Values are `N`/`Y`, not 0/1 as the dictionary says. | 0% / 0% | IN | Product type, set at approval. |
| 41 | `JobsSupported` | Jobs created or retained, self-reported | Reporting time NOT VERIFIED. Could be recorded after approval. | **Possible post-approval information.** | 0.00% / n.a. | OUT-LEAK | Cannot confirm that it is known at approval. Excluded until its timing is verified. |
| 42 | `CollateralInd` | Whether collateral was reported | Lender-reported at approval (**timing NOT VERIFIED**). | Low to moderate. | 0.93% / 1.34% | IN | Reported by the lender; timing NOT VERIFIED (see gaps). Blank kept as a level. |
| 43 | `SoldSecMrktInd` | Sold on the secondary market (once `Y`, stays `Y`) | Recorded when the loan is sold, which is later than approval. | **Post-approval event.** | 75.04% / n.a. | OUT-LEAK | A later sale cannot be known at the decision. |
| 44 | `source_file` | Source CSV name (added by this project) | Technical. | Not applicable. | n.a. | TECH | Row reference for tracing. Not a predictor. |
| 45 | `source_row` | 0-based row position within the source file (added by this project) | Technical. | Not applicable. | n.a. | TECH | Row reference, unique with `source_file`. **Not a loan identifier.** |

The table has 45 rows: the 42 source fields, plus the derived `NaicsSector` (row 26), plus the two
technical references (rows 44 and 45).

## Baseline predictors (IN)

`GrossApproval`, `SBAGuaranteedApproval`, `TermInMonths`, `RevolverStatus`, `ProcessingMethod`,
`NaicsSector` (with `unknown` level), `BorrState`, `ProjectState`, `BusinessType`, `BusinessAge`,
`FranchiseStatus` (`coded` / `unknown`), `CollateralInd`.

Twelve candidates, and each one is a hypothesis about approval-time availability until it is
verified. The baseline is the minimum honest set, chosen before any model is fitted.

> **Superseded for Stage 3+.** Later evidence removed four of these: `TermInMonths` (outcome
> leakage), `CollateralInd` and `BusinessAge` (era-coded), and `NaicsSector` (era proxy, kept as a
> sensitivity only). The Stage 3+ feature set is in `configs/experiments.toml` and
> [model_card.md](model_card.md). This list is kept as the record of the original design.

## Known gaps to verify (Stage 2)

1. Whether `SBAGuaranteedApproval` and `GrossApproval` are ever amended after approval.
2. Whether `CollateralInd` is set at approval or later.
3. The timing of `JobsSupported` (excluded until verified).
4. Whether blank `FranchiseCode` means not franchised.
5. Whether the `BusinessAge` and `ProcessingMethod` category lists match the SBA documentation.
6. Why `InitialInterestRate` is blank before FY2009 (a data-capture change, or a missing field).
