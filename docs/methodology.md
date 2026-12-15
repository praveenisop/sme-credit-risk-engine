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
- **Drift:** population stability index (PSI) for the score and each predictive feature, against the training population; total-variation distance for structural categorical features.
- **Explanations:** TreeSHAP (LightGBM `pred_contrib`) or exact linear terms.
- **Ablation:** drop each feature, and add NAICS, ranked by out-of-fold calibrated validation log loss.

## 7. Bayesian hierarchical challenger

- **Model:** a logistic regression in PyMC with partially pooled state intercepts (non-centred) and banded inputs, fitted on exact binomial cells. 469,233 loans collapse to 15,017 cells.
- **Sampling:** v1: NUTS, 4 chains × (1,000 tuning + 1,000 draws). v2 (Phase 5): 4 chains × (3,000 tuning + 2,000 draws), target acceptance 0.95. Results are in [model_card.md](model_card.md).
- **Checks:**
  - R-hat, effective sample size and divergences are reported;
  - prior sensitivity uses three prior settings;
  - a posterior predictive check compares predicted with observed yearly default counts; in v2 it is also applied to BusinessType, size band and processing band, in development and out of time.
- It is calibrated by the same leave-one-year-out rule. It provides credible intervals for PD; it is not the champion.

## 8. Expected loss and decisions

- **Expected loss:** EL = PD × LGD × EAD.
  - PD comes from the calibrated champion.
  - "LGD" in this project always means one of two things: (a) the **Measured severity proxy**, or (b) an **Assumed** value. The proxy is GrossChargeOffAmount ÷ GrossApproval for defaulted (charged-off within five years) loans, amount-weighted over FY1991–2003, giving 0.626 (`reports/phase4/severity_proxy.json`). It is conditional on default, gross of the SBA guarantee, gross of recoveries, and not discounted. It is not economic LGD. Severity exceeds 1 for 2.7% of development defaults (cause not verified), so the proxy is not bounded by 1 in the data.
  - EAD is the approved amount × CCF 1.0 (Assumption).
- **Lender view:** the lender's share of the loss is LGD × (1 − guaranteed share × share honoured).
- **Horizon reconciliation.** The PD model predicts a five-year cumulative charge-off probability (`pd_horizon_years = 5.0`). The carry is earned over an assumed three-year loan life (`expected_life_years = 3.0`, Assumption). The model converts the five-year PD to a life PD with a constant-hazard assumption, `PD_life = 1 − (1 − PD_5)^(L/5)`, and uses that life PD for expected loss and profit. Break-even PD is solved on the life PD and reported on the five-year scale. The Phase 4 outputs that used the unconverted PD are preserved in `reports/phase4_superseded_one_horizon/`. Annual figures (÷ horizon, uniform timing, Assumption) are labelled separately from five-year cumulative figures.
- **Expected profit** is not linear in the five-year PD once converted, but it is monotone in it, so each loan has a **break-even PD**. A loan is approved if its PD is below it. Every economic input is a labelled Assumption in `configs/risk.toml`.
- **Scenarios** shift PD on the log-odds scale and add to LGD. They are sensitivity cases, not macroeconomic forecasts.
- **Back-test:** expected loss is compared with the realised charge-off proxy by cohort.

This is **not** an IFRS 9 methodology: there is no staging, lifetime ECL, forward-looking scenarios or discounting.

## 9. Reproducibility and governance

- **Environment:** pinned with `uv.lock` and `.python-version`; fixed seeds; deterministic LightGBM.
- **Model files:** saved with SHA-256 hashes and the scikit-learn and LightGBM versions; loading refuses tampered files or mismatched versions.
- **Experiment registry:** `reports/experiments/registry.json`, where every entry carries the test-window protocol.
- **App bundle:** aggregates and models only, hash-verified, with a privacy gate (forbidden columns, at most 5,000 rows per table, small-cell suppression).
- **CI** runs lint, format, lockfile, requirements and test checks on every push.

## 10. Phase 5: institutional hardening

Phase 5 retrains no existing model and changes no target, sample, window, feature or
champion. It adds evidence and two new challengers. Configuration:
`configs/hardening.toml`. Change history: [model_change_log.md](model_change_log.md).

- **Internal validation** (`sme_credit.validation`; not external or independent; report in
  [validation_report.md](validation_report.md)):
  - every stored model is rescored from its artefact, and the run stops unless every stored metric is reproduced exactly;
  - 95% block-bootstrap intervals resample approval months within approval year (500 replicates); approval-year blocks are shown for comparison;
  - calibration-dependent metrics (CITL, calibration slope, O/E) use a **refit** scheme that re-estimates the calibrator in every replicate (primary); the fixed-calibrator scheme is a sensitivity check that understates uncertainty. ROC-AUC, log loss and Brier also use the refit scheme, because out-of-fold calibration on validation applies a different map to each year and so is not monotone across the window. PR-AUC has no interval. No scheme refits the LightGBM or logistic model (**not quantified**);
  - **paired** differences against the champion use the same resampled loans;
  - calibration-in-the-large is the intercept of an offset logistic model, alongside the calibration slope and O/E;
  - reliability deciles, segment rates and year rates carry approval-month block-bootstrap intervals; the Wilson columns are naive (independent loans) and are not used for inference;
  - Brier skill is measured against the training prior, the last matured cohort (t−6) and the window's own rate (infeasible);
  - threshold performance uses cut-offs fixed on validation;
  - segment calibration suppresses segments under 500 loans or 20 defaults;
  - the report ends with a rule-based model-risk rating.
- **Survival and competing risks** (`sme_credit.survival`,
  [survival_analysis.md](survival_analysis.md)):
  - discrete loan-year intervals from first disbursement;
  - charge-off and repayment are competing events;
  - nonparametric cumulative incidence and a multinomial discrete-time regression;
  - the five-year cumulative PD is calibrated with the champion's protocol.
- **Bayesian reliability** (`sme_credit.modelling.bayes_reliability`):
  - the same model as v1, sampled longer (4 × 2,000 draws after 3,000 tuning, target acceptance 0.95);
  - convergence rule: R-hat < 1.01, bulk and tail ESS ≥ 400, no divergences, BFMI ≥ 0.3;
  - checks: prior predictive, posterior predictive by year and segment, prior sensitivity, and interval widths for seen and unseen states.
- **Portfolio economics** (`sme_credit.risk.portfolio`):
  - expected loss split into gross, guarantee-borne and lender-retained parts;
  - RAROC under a flat capital ratio (an Assumption);
  - concentration (HHI);
  - segment EL;
  - an Illustrative stress grid over PD shift, LGD add-on and guarantee honouring;
  - a register of quantities that are Not Available.
- **Monitoring** (`sme_credit.monitoring`):
  - historical replay by approval cohort of score and predictive-feature PSI (leading indicators; structural features use TVD, see below) and O/E and ROC-AUC drop (lagging);
  - GREEN, AMBER and RED states from configurable thresholds, each with an action;
  - **structural features** (`structural_features` in `configs/hardening.toml`, currently `ProcessingMethod`) are monitored with a total-variation distance (TVD) of the category mix (`tvd_<feature>` columns; `structural_mix_change` is the maximum across structural features), not PSI. Legacy PSI of a categorical with vanished training levels hits the 1e-6 floor and is not interpretable (see `categorical_psi` docstring). Structural features do not set the predictive feature state or the overall state. They have their own structural state (`structural_mix_amber = 0.10`, `structural_mix_red = 0.20`, Assumptions), driven by the TVD and by the share of loans in categories unseen in training (`categorical_psi_seen` reports PSI over seen levels only). Rationale: the category mix changes with programme codes appearing or disappearing (for example Low Documentation Program: 124,533 loans before FY2009, none after; the cause is NOT VERIFIED in the dataset). Without this rule, one categorical's PSI of 4–8 made every cohort RED;
  - the overall state is therefore an explicit rule, not a fixed value: the worst of score PSI, the predictive feature PSI, O/E and ROC-AUC drop; tests show that a structural change alone does not make a cohort RED and that predictive drift still does;
  - a version record of artefact, data and config hashes and package versions.
