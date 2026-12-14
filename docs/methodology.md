# Modelling methodology

This document gives the end-to-end method in one place. The detailed design is in [modelling_design.md](modelling_design.md), the mathematics in [stage3_teaching.md](stage3_teaching.md), and the measured results in [model_card.md](model_card.md).

## 1. Data and target

- **Source.** The US SBA 7(a) FOIA loan file: four public CSVs, 1,976,761 rows. Provenance, URLs and hashes are in [data/raw/README.md](../data/raw/README.md), and field definitions in [data_dictionary.md](data_dictionary.md).
- **De-identification.** Borrower name, street, city and ZIP code, and the franchise (business) name, are dropped before anything else runs (`sme_credit.deidentify`). Lender fields stay in the gitignored working data but are not model inputs and never appear in any published output. Raw and derived data are gitignored.
- **Target.** A loan is a default (1) if it was charged off within five years of first disbursement. Repaid loans and loans still performing at five years are 0. `ChargeOffDate` is an observed proxy for the default date. Loans with withheld outcomes (FOIA `EXEMPT`), cancellations and cohorts not yet five years old are excluded under documented rules ([modelling_design.md](modelling_design.md) sections A–C).
- **Population.** 1,203,362 loans approved FY1991–2016, after exclusions and removal of exact source duplicates.

## 2. Temporal split (by approval year)

| Window | Approval years | Loans | Default rate | Role |
|---|---|---|---|---|
| Development | FY1991–2008 | 858,505 | 13.0% | Training. Primary FY1991–2003; full FY1991–2008 as challenger |
| Validation | FY2009–2011 | 120,000 | 5.8% | All selection and calibration |
| Test | FY2012–2014 | 120,460 | 3.6% | **Exploratory**: inspected during diagnosis, never used for decisions |
| Stress | FY2015–2016 | 104,397 | 4.2% | Informational: withheld outcomes above the 5% maturity limit |

All figures are Measured (`reports/phase1/temporal_split_report.md` and `reports/phase3/results.json`).

## 3. Features and leakage control

- **Inputs** are loan attributes known at approval: approved amount and guaranteed amount (log-transformed for logistic regression), processing method, revolver flag, borrower and project state, business type, and franchise status.
- **Exclusions with evidence:**
  - `TermInMonths` leaks the outcome.
  - `CollateralInd` and `BusinessAge` are era-coded.
  - Interest-rate fields are blank before FY2009.
  - NAICS sector proxies the era, and is tested only as a sensitivity.
- **Leakage screen.** Before any fit, a one-feature LightGBM is trained for each input. The run stops if any single input reaches validation ROC-AUC above 0.80.

## 4. Candidate models

- **Logistic regression** with an L2 penalty, alpha ∈ {0, 1, 10, 100}.
- **LightGBM**: 8 shallow, regularised configurations (learning rate 0.05; 200 or 500 trees; 15 or 63 leaves; at least 500 loans per leaf; λ ∈ {0, 10}). It uses native categorical handling and is deterministic.
- Both families are fitted on both training windows, giving 24 fits with seed 42.
- The best candidate per family and window, by validation log loss, becomes a finalist.

## 5. Calibration and champion selection

- For each finalist, the calibration method (none, Platt or isotonic) is chosen by **leave-one-approval-year-out** log loss within validation: fit on two years, score the third.
- The champion is the finalist with the lowest out-of-fold calibrated validation log loss. Its calibrator is then refitted on all of validation and applied unchanged to test and stress.
- The test window plays no part in any choice.

## 6. Evaluation

- **Metrics:** ROC-AUC, PR-AUC, Brier score, log loss, calibration intercept and slope, and mean PD against the observed rate. Raw and calibrated versions are reported for validation, test and stress.
- **Uncertainty:** 95% row-bootstrap intervals (200 replicates). These ignore correlation between loans in the same cohort, so they are too narrow for statements about future cohorts.
- **Breakdowns:**
  - by approval year;
  - by segment (business type, processing method, franchise, revolver, size band), with fewer than 500 loans suppressed;
  - reliability bins.
- **Drift:** population stability index (PSI) for the score and each feature, against the training population.
- **Explanations:** TreeSHAP (LightGBM `pred_contrib`) or exact linear terms.
- **Ablation:** drop each feature, and add NAICS, ranked by out-of-fold calibrated validation log loss.

## 7. Bayesian hierarchical challenger

- **Model:** a logistic regression in PyMC with partially pooled state intercepts (non-centred) and banded inputs, fitted on exact binomial cells. 469,233 loans collapse to 15,017 cells.
- **Sampling:** NUTS with 4 chains × 1,000 draws.
- **Checks:**
  - R-hat, effective sample size and divergences are reported;
  - prior sensitivity uses three prior settings;
  - a posterior predictive check compares predicted with observed yearly default counts.
- It is calibrated by the same leave-one-year-out rule. It provides credible intervals for PD; it is not the champion.

## 8. Expected loss and decisions

- **Expected loss:** EL = PD × LGD × EAD.
  - PD comes from the calibrated champion.
  - LGD is a **Measured severity proxy**: charge-off ÷ approved amount, amount-weighted FY1991–2003, value 0.626. It is not economic LGD.
  - EAD is the approved amount × CCF 1.0 (Assumption).
- **Lender view:** the lender's share of the loss is LGD × (1 − guaranteed share × share honoured).
- **Expected profit** is linear in PD, so each loan has a **break-even PD**. A loan is approved if its PD is below it. Every economic input is a labelled Assumption in `configs/risk.toml`.
- **Scenarios** shift PD on the log-odds scale and add to LGD. They are sensitivity cases, not macroeconomic forecasts.
- **Back-test:** expected loss is compared with the realised charge-off proxy by cohort.

This is **not** an IFRS 9 methodology: there is no staging, lifetime ECL, forward-looking scenarios or discounting.

## 9. Reproducibility and governance

- **Environment:** pinned with `uv.lock` and `.python-version`; fixed seeds; deterministic LightGBM.
- **Model files:** saved with SHA-256 hashes and the scikit-learn and LightGBM versions; loading refuses tampered files or mismatched versions.
- **Experiment registry:** `reports/experiments/registry.json`, where every entry carries the test-window protocol.
- **App bundle:** aggregates and models only, hash-verified, with a privacy gate (forbidden columns, at most 5,000 rows per table, small-cell suppression).
- **CI** runs lint, format, lockfile, requirements and test checks on every push.
