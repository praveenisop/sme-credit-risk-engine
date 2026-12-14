# Modelling design: five-year charge-off classification (protocol, no models trained)

Status: **protocol. No model has been trained.** Every number is Measured from the full 1,976,761-row release by:
- `python -m sme_credit.deidentify` (de-identified file),
- `python -m sme_credit.duplicates` (duplicate provenance, `data/interim/duplicates/`),
- `python -m sme_credit.labels` (scenario counts, `data/interim/labels_summary.json`),
- `python -m sme_credit.sample` (modelling sample and manifest, `data/processed/`).

All outputs are gitignored. Scope: US SBA 7(a) loans only. Results do not generalise to iwoca or to UK/German SME lending ([responsible_use.md](responsible_use.md)).

Companion: [feature_availability.md](feature_availability.md).

---

## A. Target definition

### A.1 Notation

- `S_i`: first disbursement date (`FirstDisbursementDate`), the time origin.
- `H = 5` years. Horizon end `E_i = S_i + H` (calendar years).
- `c`: observation cut-off, the single `AsOfDate` value, `c = 2026-09-30`. **Assumption:** `AsOfDate` is the observation cut-off (NOT VERIFIED against SBA documentation).
- `C_i`: recorded charge-off date (`ChargeOffDate`). `L_i`: `LoanStatus`.

### A.2 Event, label and eligibility

Eligible (enters the population) if all hold: `S_i` present; `E_i <= c`; `L_i` is `PIF` or `CHGOFF`.

```
Y_i = 1   if L_i = CHGOFF and S_i <= C_i <= E_i        recorded charge-off within H
Y_i = 0   if L_i = PIF                                  repaid, so it cannot default later
Y_i = 0   if L_i = CHGOFF and C_i > E_i                 no charge-off within H
```

Primary estimand: cumulative incidence `P(default by H | eligible)`, with repayment as a competing outcome coded 0. This is not the probability of default conditional on the loan still being active.

### A.3 Recorded charge-off is not economic default

`ChargeOffDate` is the lender's recorded charge-off. It is an observed proxy. The economic default date (unpaid obligation, loss recognition, recovery) may differ, and the file does not contain it. A label built on it is "charged off by date X, as recorded".

### A.4 Handling by status

| Status | Count (full file) | Treatment | Reason |
|---|---|---|---|
| `PIF` | 1,189,078 | `Y = 0` if eligible | Repaid loans cannot default later. The PIF date is not used, so the 2005 batch cannot move the label. |
| `CHGOFF` | 222,294 | `Y` by date, if eligible | Uses `ChargeOffDate`. Blank or inconsistent dates excluded (A.5). |
| `EXEMPT` | 298,239 | **Excluded**, bounds reported (section E) | Defined as disbursed, not cancelled, paid in full or charged off, with the outcome withheld (FOIA Exemption 4). Coding it 0 or 1 would invent an outcome. |
| `CANCLD` | 245,627 | Excluded (not exposed) | Never disbursed. |
| `COMMIT` | 21,523 | Excluded (not exposed) | Approved, not disbursed. |

### A.5 Charge-off date availability

- Blank `ChargeOffDate` for 1,754,467 non-CHGOFF rows (expected) and for **64 CHGOFF rows** (0.03% of CHGOFF rows).
- In the primary population, 56 eligible CHGOFF loans have no date and are excluded.
- Dates after `c`: 21 rows in total, 5 in the primary population, excluded.
- Dates before disbursement: 4 rows, all in the primary population, excluded.

### A.6 Impact of each exclusion (Measured, full file, primary target)

| Reason | Rows | Share of 1,976,761 |
|---|---|---|
| Included (`Y` observed) | 1,371,172 | 69.4% |
| Not exposed (`CANCLD`, `COMMIT`) | 267,150 | 13.5% |
| Horizon not complete | 252,202 | 12.8% |
| Outcome withheld (`EXEMPT`, horizon complete) | 84,377 | 4.3% |
| No disbursement date | 1,795 | 0.1% |
| Charge-off date missing | 56 | <0.01% |
| Charge-off date after `c` | 5 | <0.01% |
| Charge-off before disbursement | 4 | <0.01% |

The rows sum exactly to 1,976,761. Within the included population: 1,154,351 repaid, 80,316 charged off after `H`, and 136,505 charged off within `H`.

### A.7 Time origin

Disbursement is the origin. Using approval date for the 1,795 rows with no disbursement date changes the rate by 0.004 points (9.9554% to 9.9510%). Disbursement can lag approval a great deal: 1,586 loans lag more than five years, and 45 lag more than ten (maximum 9,132 days). These are kept with the stated origin rule and become censored for their cohort.

### A.8 Five-year maturity: modelling assumption, and the cohort check

**Modelling assumption.** `H = 5` years is a modelling choice, not a fact about the data. The maturity limits in section C are also assumptions. Both are recorded in `configs/modelling.toml`.

**Mathematical verification, per cohort.** For each approval year `k` in the sample, the requirement is

`max_{i in k} (S_i + H) <= c`

The sample builder computes the latest horizon end for each cohort from the sample rows and compares it with the cut-off. Result (Measured, `cohort_horizon_check` in the manifest):

- All 26 cohorts (FY1991–FY2016) satisfy the requirement. `horizon_violations_in_sample = 0` across 1,203,362 rows.
- The tightest margins are FY2014 (latest horizon end 2026-08-31, 30 days before `c`), FY2013 (2026-08-14, 47 days) and FY2016 (2026-07-29, 63 days).
- FY2000 has the latest horizon end among FY1991–FY2000 (2025-04-14). It is inside the cut-off, and it follows from the latest FY2000 disbursement in the manifest.

Cohorts whose latest disbursement is after `c - H` are not in the sample at all. Their loans are excluded by the horizon rule (section A.6) and are counted as censored in section C.

---

## B. Duplicates (investigated, decided)

### B.1 Three questions, kept apart

Every row was tested against three different definitions. The row is identified by its file and 0-based row number:

1. **Exact source duplicate**: identical to an earlier row in all 42 raw fields. Only these rows are removed.
2. **Match after identifier removal**: identical in every retained field after `BorrName`, `BorrStreet`, `BorrCity`, `BorrZip` and `FranchiseName` are dropped, but not an exact source duplicate.
3. **Quasi-key repeat**: shares the eight quasi-key fields (approval date, gross approval, term, NAICS code, borrower state, project state, business type, lender ID) with an earlier row. A diagnostic, not evidence of duplication.

A match of retained fields does **not** show that two rows are the same loan.

### B.2 Reconciliation (Measured)

The earlier counts reconcile exactly with the new classes:

| Count (later copies, full file) | Value | Source |
|---|---|---|
| Exact source duplicates (raw, 42 fields) | 1,923 | audit: 1,923 |
| Retained-field matches (de-identified) | 2,450 | = 1,923 + 527 |
| Match only after identifier removal | 527 | 2,450 − 1,923 |
| Quasi-key repeats | 9,389 | audit: 9,389 |

**Why 527.** All 527 pairs lie within one source file, and each pair differs in at least one dropped borrower field. The pattern (from counts only):

- street differs, name the same: 201 pairs;
- name differs, street the same: 150 pairs;
- other combinations of name, street, city and ZIP: 176 pairs.

Some of these pairs may be genuinely different borrowers at the same address (for example a multi-site business), and some may be one loan recorded twice with changed fields. Neither can be verified from the file. So the 527 are kept.

### B.3 Effects in the primary population (Measured)

| Class (exclusive, in priority order) | Rows in primary | Defaults | Treatment |
|---|---|---|---|
| Exact source duplicate (later copy), all approval years | 426 | 0 | 341 removed from the sample (FY1991–2016); 85 lie in FY2017+ cohorts outside the windows |
| Match after identifier removal | 157 | 1 | Kept, flagged |
| Quasi-key repeat only | 3,466 | 57 | Kept, diagnostic |
| None | 1,367,123 | 136,447 | Kept |

- Primary population: 1,371,172 rows, 136,505 defaults, rate 9.9554%.
- Table B.3 is for **all approval years** (the labels-included population). After removing all 426 exact later copies: 1,370,746 rows, 136,505 defaults, rate **9.9584%** (effect +0.003 points). The sample removes only the 341 inside the windows; see [section H](#h-population-reconciliation-phase-1).
- Sensitivity if the 157 identifier-only matches were also removed: 9.9595%.

Duplicates removed from the sample (within the approved windows) are therefore exact source duplicates only. The removal is applied by `sme_credit.sample` using the provenance file (`exact_source_duplicate_of`). The provenance file is kept (`source_file`, `source_row` and the reference to the first matching row, no personal fields).

---

## C. Validation protocol

### C.1 Cohort maturity verdicts (Measured)

| Window | Approval FYs | Censored share of disbursed | Withheld share of resolved | Verdict |
|---|---|---|---|---|
| Development | FY1991–FY2008 | 0.0003% (3 loans) | 0.54% | Pass |
| Validation | FY2009–FY2011 | 0.002% (2 loans) | 1.65% | Pass |
| Test (primary) | FY2012–FY2014 | 0.008% (10 loans) | 3.68% | Pass |
| Stress | FY2015–FY2016 | 0.025% (28 loans) | 6.78% | **Fail** on withheld share (limit 5%): descriptive only |
| Not used | FY2017–FY2021 | 0.02% (FY2017) to 9.6% (FY2021) | 15% to 48% | Not used: outcome completeness unreliable |

The limits (censored share at most 0.1%; withheld share at most 5%) are assumptions. The stress verdict is recorded so that it is not read as mature.

### C.2 Cohort separation

Each approval year is in exactly one window (26 years, 0 in more than one). Windows are contiguous and split by `ApprovalFY`. No random split.

### C.3 What is fitted on which data

| Component | Fitted on | Notes |
|---|---|---|
| Preprocessing (level sets, missing-value handling, scaling) | Development only | Unseen levels in validation or test map to an "other" level fixed on development. |
| Model parameters | Development | |
| Hyperparameters | Validation | |
| Calibration map | Validation | Fitted on validation predictions of the development model. |
| Test | Nothing | Evaluated once, after all choices are fixed. |

Refitting on development plus validation after selection is not planned. If it is done, calibration must be refitted out-of-sample and recorded.

### C.4 Preventing test leakage

- The test window is read only by one final-evaluation script, which logs each access. No tuning code reads it.
- Any choice made after seeing test results is reported as exploratory.
- Any specification change changes the manifest hash, so a result is tied to one specification.

### C.5 Confidence intervals and temporal analysis

- Rates: Wilson 95% intervals (computed; manifest `wilson95`).
- AUC: cluster bootstrap resampling approval years within the window, 2,000 replicates, seed 42.
- Calibration: Brier score, calibration-in-the-large, reliability bins, each with a bootstrap interval by approval year.
- Temporal: performance by approval year, with a minimum count before a year's metric is reported.

None of the model intervals has been computed, because no model exists.

---

## D. Missing and era-dependent fields

### D.1 Interest-rate fields (decided: excluded from the primary baseline)

`InitialInterestRate` and `FixedorVariableInterestInd` are blank by approval year (Measured, manifest `unknown_by_approval_fy`):

- 100% for FY1991–FY2008;
- 11.3% for FY2009;
- 0% from FY2010 onward.

They cannot be used in the development window. Excluded from the baseline.

**Post-2009 sensitivity experiment (designed, not run).** Restrict to approvals from FY2010. Counts below are before duplicate removal (labels summary, Measured):

| Role | Approval FYs | Included | Defaults | Rate |
|---|---|---|---|---|
| Development | FY2010–FY2011 | 83,929 | 3,750 | 4.47% |
| Validation | FY2012 | 37,792 | 1,322 | 3.50% |
| Test | FY2013–FY2014 | 82,780 | 2,955 | 3.57% |

The experiment would contain the rate fields and compare against the same model without them. Its limits: the development window has two cohorts and about 84,000 loans, and the default level is much lower than the full-history level (4.5% against 13.0%). Any result would therefore be a different question from the primary one. It is run only as a separate, labelled experiment.

### D.2 NAICS sector (decided: candidate, with an explicit unknown level)

Blank share of `NaicsCode` by approval year (Measured, manifest):

- FY1991–FY1998: 55–58%;
- FY1999–FY2000: 42–45%;
- FY2001 onward: 0.2% in FY2001, 0% from FY2002.

In the sample, 53.4% of FY1991–FY2000 rows are `unknown`, against 0.008% of FY2001 and later rows. Of all `unknown` rows, 99.96% are FY1991–FY2000.

So `unknown` acts as a **proxy for the historical period**. Decision:

- Keep `NaicsSector` as a candidate, with `unknown` as its own level.
- Any model result is reported with and without `NaicsSector`. The `unknown` level must not be read as an industry effect.

### D.3 Franchise status (decided: explicit unknown category)

`FranchiseCode` is blank for 84–96% of loans in every approval year. `FranchiseStatus` is `coded` when the code is present and `unknown` when it is blank. Blank is **not** read as "not franchised", because that reading is NOT VERIFIED. In the sample, `coded` is 5.1% (validation) to 9.6% (stress) of rows.

---

## E. Sensitivity analysis

Each row is a scenario from `labels_summary.json` (full file, default rate among included loans, before duplicate removal), unless marked.

| Question | Scenario | Included | Defaults | Default rate | Reading |
|---|---|---|---|---|---|
| Primary | `primary_5y` | 1,371,172 | 136,505 | 9.955% | Baseline. |
| Exact duplicates | removed (provenance rule, section B) | 1,370,746 | 136,505 | 9.958% | Effect +0.003 points. |
| Identifier-only matches | also removed | 1,370,589 | 136,504 | 9.959% | Effect +0.004 points. Not applied. |
| `EXEMPT` | coded 0 (lower bound) | 1,455,549 | 136,505 | 9.378% | Lower bound. |
| `EXEMPT` | coded 1 (upper bound) | 1,455,549 | 220,882 | 15.175% | Upper bound. Bounds are reported, not averaged. |
| Charge-off date missing | coded default | 1,371,228 | 136,561 | 9.959% | +0.004 points. |
| Charge-off date missing | coded non-default | 1,371,228 | 136,505 | 9.955% | Under 0.001 points. |
| Charge-off anomalies | coded default | 1,371,181 | 136,514 | 9.956% | Under 0.001 points. |
| First-disbursement date missing | approval date as origin | 1,372,965 | 136,624 | 9.951% | −0.004 points. |
| Negative lag (disbursed before approval) | excluded (988 rows) | 1,370,236 | 136,441 | 9.958% | Under 0.01 points. |
| 2005 PIF batch | 277,277 batch rows excluded | 1,094,873 | 136,505 | 12.468% | **Not neutral.** Every batch row is repaid, so removing them removes only `Y = 0` rows. |
| Observed events | keep incomplete horizons with an observed default | 1,409,490 | 141,747 | 10.057% | Strict horizon rule removes some recent defaults. |
| Horizon | 3 years | 1,398,010 | 66,737 | 4.774% | Level changes, so compare only within one horizon. |
| Horizon | 7 years | 1,321,848 | 174,882 | 13.230% | As above. |

Reading: the data-quality choices (duplicates, missing dates, anomalies, negative lags, charge-off missing) move the rate by at most 0.01 points. The `EXEMPT` bounds (9.4% to 15.2%) and the 2005 batch (9.96% to 12.47%) are material.

Pre-specified rule: a conclusion is **robust** if it holds under the primary target and both `EXEMPT` bounds. If it holds only under one bound, it is reported as **dependent on withheld outcomes**.

---

## F. Reproducibility

| Item | Value or location |
|---|---|
| Raw inputs | Four CSVs in `data/raw/`, read-only. Full SHA-256 and size verified against `download_manifest.json` (all four match). |
| Specification | `configs/modelling.toml`. Hash in the sample manifest (`spec_sha256`). |
| Duplicate provenance | `data/interim/duplicates/provenance.csv.gz`, with `duplicate_summary.json`. Hash in the sample manifest (`provenance_sha256`). |
| Modelling sample | `data/processed/sba_7a_modelling_sample.csv.gz` (gitignored), with `sba_7a_modelling_sample.manifest.json`. |
| Row references | `source_file` and `source_row` (0-based position in the file). Technical references. Not loan or borrower identifiers. |
| Personal fields | None in the sample or provenance. `BorrName`, `BorrStreet`, `BorrCity`, `BorrZip` and `FranchiseName` are dropped before processing. Tests check this. |
| Random seed | `random_seed = 42`, reserved for model stages. Data construction uses no randomness. |
| Split definition | By `ApprovalFY`, from the specification. Deterministic. |
| Gzip | Written with mtime 0, so equal content gives equal bytes. |
| Chunk-size invariance | Tested (`tests/test_sample.py`). |
| Re-run order | `deidentify`, then `duplicates`, then `labels`, then `sample`, then `reconcile`, then `report` and `validate`. Run time not yet measured for the whole chain. |

---

## H. Population reconciliation (Phase 1)

Every source row has exactly one status (`sme_credit.reconcile`, row-level file `data/interim/reconciliation/row_status.csv.gz`, technical references only). The status rules are in order: label exclusion; included but outside the windows; verified exact later copy inside the windows; non-positive approval; kept.

Identities checked in code (all must hold, or the run fails):

- source rows = sum of statuses;
- labels-included rows = sum of included statuses;
- each label exclusion count equals the labels summary;
- exact later copies equal the duplicate summary (1,923);
- kept rows equal the sample rows;
- the sample removal count equals the in-window exact status count.

**Correction recorded here.** The manifest key formerly called `exact_source_duplicates_removed_from_primary` held 426, which counted exact later copies in **all** approval years. Only 341 of them fall in the windows. The key is renamed to `exact_source_duplicates_removed_from_sample` (341), and the 85 outside the windows are reported as `exact_source_duplicates_outside_windows`. No row was added to or removed from the sample by this correction; the sample hash is unchanged.

Ambiguous duplicates are preserved. The 527 identifier-only matches are never given the exact-duplicate status (regression test `tests/test_reconcile.py`).

---

## G. Decisions

Approved on 2026-12-14:
1. Five-year fixed-horizon charge-off classification as the initial target.
2. Windows: development FY1991–FY2008, validation FY2009–FY2011, primary test FY2012–FY2014, stress FY2015–FY2016 (descriptive only, as it fails the withheld limit).
3. Bank fields and `LocationID` excluded from the baseline.
4. Approval-time availability treated as a hypothesis, verified field by field.
5. FY2017–FY2021 not used in the primary evaluation.
6. Hazard modelling and competing risks are conditional future research.

Approved on 2026-12-14 (with corrections):
7. Only verified exact source duplicates are removed (section B).
8. The five-year maturity requirement is a modelling assumption, verified per cohort (section A.8).
9. Interest-rate fields are excluded from the primary baseline. A post-2009 sensitivity experiment is designed (section D.1).
10. `NaicsSector` is a candidate with an explicit `unknown` level, evaluated with and without (section D.2).
11. `FranchiseStatus` keeps an explicit `unknown` category (section D.3).

Still open:
- Whether to accept the maturity limits (0.1% censored, 5% withheld) as stated assumptions.
- Whether the stress window stays descriptive only.
