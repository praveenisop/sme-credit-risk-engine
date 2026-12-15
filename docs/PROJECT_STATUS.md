# Project status

Stage numbers follow the project roadmap below. They are not reused or renumbered.

| Stage | Roadmap item |
|---|---|
| 0 | Setup: repository, environment, structure, tests |
| 1 | Data acquisition and documentation |
| 2 | Exploratory analysis and data-quality checks |
| 3 | Baseline default model (logistic regression) with temporal validation |
| 4 | Probability calibration and calibration metrics |
| 5 | Gradient boosting and comparison against the baseline |
| 6 | Discrete-time hazard modelling |
| 7 | Competing risks: default, repayment, remaining open |
| 8 | Explainability (SHAP) and reason codes |
| 9 | Expected-loss and expected-profit decision logic |
| 10 | Bayesian hierarchical modelling |
| 11 | Customer lifetime value |
| 12 | Streamlit decision-support app |
| 13 | Monitoring, drift detection and governance documentation |

## Current position

| Stage | Name | Status |
|---|---|---|
| 0 | Setup | **Complete** |
| 1 | Data acquisition and documentation | **Complete.** Four 7(a) CSVs downloaded, verified and audited in full. De-identified working dataset created. |
| 2 | Exploratory analysis and data-quality checks | **Phase 1 (analytical dataset) complete, pending your review.** Population reconciliation, target specification, exclusion, missingness, cohort, feature and temporal split reports generated. Exploratory analysis of approval-time predictors not started. |
| 3 | Baseline default model (logistic regression) with temporal validation | **Complete.** v1/v2 baselines diagnosed and superseded (they used the leaky `TermInMonths`). Regularised logistic regression is now a finalist in the Stage 3–5 experiment registry. |
| 4 | Probability calibration and calibration metrics | **Complete.** Platt and isotonic, chosen by leave-one-approval-year-out log loss within validation. |
| 5 | Gradient boosting and comparison against the baseline | **Complete.** LightGBM champion (full window, isotonic). |
| 6 | Discrete-time hazard | **Complete as a challenger, not promoted.** Discrete-time multinomial-logit hazard model, five-year CIF calibrated and compared with the champion (Phase 5 workstream C; see [survival_analysis.md](survival_analysis.md)). |
| 7 | Competing risks: default, repayment, remaining open | **Partial.** Default and repayment are competing events. Open (`EXEMPT`) loans are censored only in a sensitivity. Cancellation is not modelled (no exit date). Repayment hazards are reported, not interpreted (2005 batch dates). |
| 11 | Customer lifetime value | **Not started.** |
| 8 | Explainability and reason codes | **Complete.** TreeSHAP / linear contributions, ablation, NAICS sensitivity. |
| 9 | Expected loss and decision logic | **Complete** with a Measured severity proxy and labelled Assumptions. Not IFRS 9. |
| 10 | Bayesian hierarchical modelling | **Complete** as a challenger (PyMC). Convergence caveat: v1 R-hat up to 1.027 (not served); v2 passes under the default and wide priors and fails the bulk-ESS rule under the tight prior (396 < 400). Neither is promoted. |
| 12 | Streamlit app | **Built and tested locally.** Not deployed; deployment needs your accounts. |
| 13 | Monitoring and governance | **Partial.** Historical replay with PSI on predictive features (seen levels) and total-variation distance on structural features, model card, registry, CI workflow. No live monitoring. |

No monthly panel has been built. Measured performance below is not evidence of generalisation beyond the SBA 7(a) data, and in particular not to UK or German SME lending.

## Stages 3–5, 8–10, 12: advanced modelling, risk engine and app (current)

Decided by you on 2026-12-14: primary training window FY1991–2003, full window FY1991–2008 as challenger, validation selects. **Test FY2012–14 is previously inspected and exploratory**: it was never used for tuning, calibration, feature selection or model choice.

- **Outcome leakage found and removed (Measured).** 91% of loans charged off within five years have a `TermInMonths` value that is not a whole number of years, against 15–23% of other loans. As a single feature it scores validation ROC-AUC 0.927. It is excluded from every Stage 3+ model, and a one-feature leakage screen now stops any run above 0.80 (`reports/phase3/leakage_screen.csv`). Every earlier model (v1, v2 and the Phase 2 diagnosis) included it, so their metrics are not comparable with those below.
- **Features:** GrossApproval, SBAGuaranteedApproval, RevolverStatus, ProcessingMethod, BorrState, ProjectState, BusinessType, FranchiseStatus (`configs/experiments.toml`).
- **Champion:** LightGBM, full window, isotonic calibration (`models/phase3/lightgbm_full.joblib`, gitignored; registry `reports/experiments/registry.json`).

| Window | ROC-AUC [95% CI] | Log loss | Brier | Mean PD | Observed |
|---|---|---|---|---|---|
| Validation (out-of-fold calibrated) | 0.6764 [0.6576, 0.6886] (refit-calibrator interval) | 0.2097 | 0.0531 | 5.76% | 5.78% |
| Test (exploratory) | 0.6073 [0.5950, 0.6196] | 0.1538 | 0.0346 | 4.84% | 3.55% |
| Stress (informational) | 0.6070 | 0.1743 | 0.0407 | 4.88% | 4.24% |

- **Bayesian challenger:** calibrated validation log loss 0.2132, so it is not the champion. v1 (Phase 3) reaches R-hat 1.022 and is no longer served. v2 (Phase 5, longer sampling) has 0 divergences and passes the convergence rule under the default prior (R-hat 1.0068, bulk ESS 532) and the wide prior, but fails under the tight prior (R-hat 1.0090, bulk ESS 396). Not promoted. The posterior predictive check misses all 21 yearly counts, because the model has no time term.
- **Out-of-time calibration (Phase 6):** the champion's mean PD is flat at about 4.8–6.4% while the observed rate falls. No recalibration was made (no matured holdout; re-fitting after seeing test outcomes would be test-tuning). Documented as a limitation.
- **Risk engine (`reports/phase4/`, re-run in Phase 6):** EL = PD × LGD × EAD, where LGD is a measured severity proxy (not economic LGD) or an Assumption. The five-year PD is converted to a three-year life PD (constant hazard, Assumption) before expected loss and profit. The superseded one-horizon outputs are in `reports/phase4_superseded_one_horizon/`.
  - LGD uses the Measured severity proxy 0.626 (charge-off ÷ approval, amount-weighted FY1991–2003). It is not economic LGD.
  - EAD uses CCF 1.0 (Assumption). All pricing and cost inputs are Assumptions.
  - Gross EL back-test: 1.7–2.0% predicted against 1.1–2.9% realised proxy by cohort.
- **App:** Streamlit, 9 pages, synthetic inputs only, verified aggregate bundle in `app/assets/` (SHA-256 manifest, privacy check). See [deployment.md](deployment.md).
- Full numbers: [model_card.md](model_card.md). Teaching notes: [stage3_teaching.md](stage3_teaching.md).

Not done: the post-2009 interest-rate sensitivity (rates are blank in the pre-2003 training window) and the duplicate-handling sensitivity.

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

## Stage 2, Phase 1: analytical dataset (complete, pending review)

Reports: [reports/phase1/](../reports/phase1/) (aggregate counts only; generated by `python -m sme_credit.report`).

Population reconciliation (Measured, full file, `python -m sme_credit.reconcile`):

| Step | Rows |
|---|---|
| Source rows | 1,976,761 |
| Label exclusions (not exposed 267,150; horizon incomplete 252,202; outcome withheld 84,377; no start date 1,795; charge-off checks 65) | 605,589 |
| Labels-included but outside the windows (FY2017+) | 167,468 |
| Exact later copy inside the windows (removed) | 341 |
| GrossApproval <= 0 (removed) | 1 |
| **Modelling sample** (development 858,505; validation 120,000; test 120,460; stress 104,397) | **1,203,362** |

All 15 identities are checked in code and pass. Two earlier figures were explained, not hidden:

- **"85-row discrepancy":** the manifest said 426 exact duplicates were removed from the primary population. That figure counted all approval years. 341 lie in the windows; 85 lie in FY2017+ cohorts and were never in the sample. The manifest keys are renamed (`exact_source_duplicates_removed_from_sample`, `exact_source_duplicates_outside_windows`). The sample is unchanged: its SHA-256 is byte-identical before and after the correction (`269bc664…`).
- **"342-row discrepancy":** labels-included rows for FY1991–2016 (1,203,704) minus 341 in-window exact copies minus 1 non-positive approval equals the sample (1,203,362). No software defect was found. The labels summary was regenerated from the same de-identified file, and its reason counts agree with the independent row-level reconciliation.

Ambiguous duplicates are preserved. The 527 identifier-only matches are not removed. In the sample, 124 of them are kept. Another 33 lie in FY2017+ cohorts and are not in the sample. Together (157) they match the duplicate summary's "primary" figure, which covers all approval years.

Six disbursement dates fall after their AsOfDate (FY2003: 1, FY2025: 1, FY2026: 4). All six are excluded as horizon-incomplete. These were the source of the unusual 2033 horizon end in the earlier per-year maturity tally. That tally is in the maturity section of the manifest; the cohort report now uses the sample-row horizon ends.

Stress window (FY2015–2016): withheld share 6.781%, above the 5% assumption. It is reported as **informational only** (gate G21: NOT MET, not required).

## Stage 2 work: target, duplicates, features, validation protocol

- Target: five-year charge-off classification (approved). Definitions, exclusions and impacts: [docs/modelling_design.md](modelling_design.md), section A. The five-year horizon and the maturity limits are modelling assumptions. The cut-off is verified per cohort (26 cohorts, all within the cut-off).
- Duplicates: classified, not assumed. `python -m sme_credit.duplicates` writes `data/interim/duplicates/` (gitignored). The counts reconcile with the audit: 1,923 exact source duplicates, 2,450 retained-field matches (527 of them only after identifier removal), 9,389 quasi-key repeats. Only the 426 exact source duplicates in the primary population are removed. Effect on the primary rate: +0.003 points.
- Features: 45-row matrix in [docs/feature_availability.md](feature_availability.md). Twelve baseline candidates. Interest-rate fields excluded from the primary baseline (blank before FY2010). NAICS sector kept as a candidate with an explicit `unknown` level, which proxies the pre-2001 period. Franchise status keeps an explicit `unknown` category.
- Modelling sample: `python -m sme_credit.sample` writes `data/processed/sba_7a_modelling_sample.csv.gz` (1,203,362 rows, gitignored), with a manifest holding the specification, input and output hashes, counts, maturity verdicts, cohort horizon checks, missingness by approval year and Wilson intervals.
- Scripts in order: `deidentify`, `duplicates`, `labels` (scenarios), `sample`, `reconcile`, `report`, `validate`.

No model has been fitted. The post-2009 interest-rate sensitivity is designed, not run.

## Stage 3 update: v2 baseline (superseded: included leaky `TermInMonths`)

- The v1 out-of-time miscalibration was diagnosed. Full evidence and hypotheses: [docs/phase2_diagnosis.md](phase2_diagnosis.md). Tables: `reports/phase2_diagnosis/`.
- Cause (Established): two era-coded features, CollateralInd (timing NOT VERIFIED; association reverses by era) and BusinessAge (category coding changes by era), carried the 2006–2008 default pattern forward. Both are removed from the primary feature set (v2). v1 results are kept in `reports/phase2_superseded_v1/`.
- Residual (Established): a base-rate shift that no feature here explains. Test mean predicted 10.9% against 3.55% observed; calibration intercept −1.33, slope 0.96.
- v2 measured (`reports/phase2/`, bootstrap 95% intervals in brackets, row bootstrap):

| Window | n | Observed | ROC-AUC | Brier | Log loss | Cal. intercept | Cal. slope | Mean predicted |
|---|---|---|---|---|---|---|---|---|
| Development (training) | 858,505 | 13.02% | 0.7942 | 0.09884 | 0.32868 | −0.001 | 1.000 | 13.02% |
| Validation | 120,000 | 5.78% | 0.7699 [0.7640, 0.7753] | 0.05744 | 0.22273 | −0.971 | 0.942 | 12.15% |
| Primary test | 120,460 | 3.55% | 0.7581 [0.7509, 0.7654] | 0.04126 | 0.17858 | −1.333 | 0.964 | 10.91% |
| Stress (informational) | 104,397 | 4.24% | 0.7376 | 0.04564 | 0.19121 | −1.143 | 0.961 | 10.93% |

- Constant development-rate benchmark on test: Brier 0.04322, log loss 0.20695. v2 beats it narrowly. v1 did not.
- Training-window decision: resolved on 2026-12-14 (primary FY1991–2003, full window as challenger). See the section above.
- Protocol caveat: the diagnosis tables print test metrics, so the primary test has been viewed during diagnosis.

## Stage 3 (Phase 2): baseline logistic regression (v1, superseded in its results)

Config: [configs/baseline.toml](../configs/baseline.toml). Code: `src/sme_credit/baseline/`. Teaching report: [docs/phase2_baseline_teaching.md](phase2_baseline_teaching.md). Reports: [reports/phase2/](../reports/phase2/).

- Features: GrossApproval, SBAGuaranteedApproval, TermInMonths (numeric); log1p on the two amounts; RevolverStatus, ProcessingMethod, BorrState, ProjectState, BusinessType, BusinessAge, FranchiseStatus, CollateralInd (categorical, explicit `unknown` level). NaicsSector, InitialInterestRate, FixedorVariableInterestInd and FranchiseCode are excluded from the primary baseline.
- Selection: candidates alpha ∈ {0, 1, 10, 100} × class_weight ∈ {none, balanced}, fitted on DEVELOPMENT rows only, selected by lowest VALIDATION log loss. Selected: **alpha = 0, class_weight = none**. Threshold: Youden J on validation, **0.165206**. Test and stress outcomes were not used for selection or threshold.
- Bootstrap: 500 row and cohort (approval-year) replicates, seed 42. Development is not bootstrapped.
- Artifact: `models/baseline_logistic_v1.joblib` with SHA-256 metadata. Gitignored (`models/`). Predictions: `data/processed/baseline/predictions.csv.gz` (gitignored).

Measured (from `reports/phase2/evaluation_metrics.json`; 95% bootstrap CIs in brackets):

| Window | n | Observed rate | ROC-AUC | PR-AUC | Brier | Log loss | Cal. intercept | Cal. slope | Mean predicted |
|---|---|---|---|---|---|---|---|---|---|
| Development (training, not evidence) | 858,505 | 13.02% | 0.8222 | 0.3805 | 0.09473 | 0.31243 | 0.0037 | 1.0024 | 13.02% |
| Validation | 120,000 | 5.78% | 0.6757 [0.6697, 0.6819] | 0.1045 [0.1002, 0.1094] | 0.08995 [0.08916, 0.09079] | 0.31222 [0.30998, 0.31450] | −2.02 [−2.06, −1.99] | 0.53 [0.51, 0.55] | 20.15% |
| Primary test | 120,460 | 3.55% | 0.6892 [0.6820, 0.6966] | 0.0743 [0.0705, 0.0786] | 0.08772 [0.08698, 0.08840] | 0.30566 [0.30381, 0.30747] | −2.55 [−2.59, −2.51] | 0.58 [0.56, 0.62] | 21.77% |
| Stress (informational) | 104,397 | 4.24% | 0.6681 [0.6608, 0.6753] | 0.0788 [0.0749, 0.0831] | 0.08887 [0.08805, 0.08968] | 0.30972 [0.30755, 0.31176] | −2.39 [−2.43, −2.35] | 0.54 [0.52, 0.57] | 21.49% |

Reference (corrected 2026-12-14): a constant development-rate predictor (13.02%) gives log loss 0.38683 and Brier 0.11327 on DEVELOPMENT rows. On the primary test it gives log loss 0.20695 and Brier 0.04322, both better than the v1 model (0.30566 and 0.08772). An earlier version of this file wrongly said the model beat the constant in every window. It did not. See the v2 diagnosis.

Confusion matrix at the validation threshold:

| Window | TP | FP | FN | TN | Precision | Recall | Specificity | Flagged |
|---|---|---|---|---|---|---|---|---|
| Validation | 5,224 | 54,815 | 1,708 | 58,253 | 8.70% | 75.36% | 51.52% | 50.03% |
| Primary test | 3,458 | 62,427 | 819 | 53,756 | 5.25% | 80.85% | 46.27% | 54.69% |
| Stress | 3,473 | 53,118 | 957 | 46,849 | 6.14% | 78.40% | 46.86% | — |

**Material finding: out-of-time miscalibration.** The model is well calibrated in development (intercept 0.00, slope 1.00). Out of time it over-predicts badly: mean predicted 21.8% against an observed 3.6% on the primary test (about 6×), and the calibration slope falls to about 0.55. Discrimination also falls from 0.82 (development) to 0.67–0.69. The development default rate is 13%, against 4–6% in later windows. The likely causes (outcome-process or cohort shift, and era-coded categories such as unknown franchise and processing method) are **hypotheses, not tested**. Recalibration (Stage 4) will be fitted on validation only and is not done.

Other facts:
- Class weighting (`balanced`) lowers validation ROC-AUC to 0.642–0.645 and worsens log loss to about 1.0. Unweighted models give 0.673–0.676. The unweighted model is selected.
- Unseen categories: only ProcessingMethod, with 207 rows (validation), 11,319 (test) and 15,550 (stress). Other categories had none. For the logistic models, inference maps them to all-zero dummy columns (equivalent to the reference level). The LightGBM champion instead receives them as missing values, routed by the learned split direction.
- All candidates converged (38–99 iterations).
- **Collinearity limitation:** BorrState = VI and ProjectState = VI are identical in every development row (they differ in one stress row). Their coefficients are therefore identical (−0.4592) and not separately identifiable. Predictions are unaffected. Regularised candidates may resolve this, but that has not been checked.

Tests and checks (2026-12-14):
- `uv run --locked pytest -q`: **153 passed**, exit 0 (28 are Phase 2 tests in `tests/test_baseline.py`; the rest include Phase 1 tests). Synthetic data.
- `uv run --locked ruff check .`: **All checks passed!**
- `uv run --locked ruff format --check .`: **56 files already formatted.**
- `uv lock --check`: **exit 0** (matplotlib added for plots).
- `uv run --locked pytest -q tests/test_privacy.py`: **22 passed**.
- Privacy scan of reports, docs, README, src, tests and configs for the local user path and name: no matches.

## Stage 2 (Phase 1) checks

- `uv run --locked pytest -q`: 125 passed before Phase 2 (superseded by the count above).
- `python -m sme_credit.validate`: required gates G01–G20, G22, G23 **PASS**; G21 informational **NOT MET**. Output: `reports/phase1/validation_gates.md`.

## Not started

- Customer lifetime value (Stage 11).
- Stage 7 "remaining open" as an explicit third outcome (only censoring is implemented) and cancellation as a competing event (no exit date in the data).
- Public deployment (needs your GitHub and Streamlit Community Cloud accounts).
- The post-2009 interest-rate sensitivity. The NAICS investigation was run as an ablation (adding NaicsSector lowers calibrated validation log loss by 0.0011).

## Privacy checks

- Git ignores every raw file, the download manifest, the de-identified dataset, the labels summary and the audit JSON. Ignore rules are covered in `tests/test_privacy.py`.
- `git ls-files data` lists only the three README files.
- No borrower name, street, city, ZIP or business name is printed, stored in the repository, or written to an output. Outputs are counts only. Tests check that sentinel names never appear.
- Scratch copies containing borrower-level bytes (the first and last 16 KB of each raw file) were **deleted** on approval. The raw files are unchanged (sizes and SHA-256 match the manifest).
- Other scratch files remain outside the repository (session scratch folder): HTML and XLSX copies of public SBA pages, helper scripts and audit logs. These contain no borrower values.

## Known limitations

- Seeds are applied (seed 42 in `configs/experiments.toml` for LightGBM, bootstrap and PyMC). LightGBM runs deterministically with `force_row_wise`.
- The 2005 PIF batch cannot be explained from the data. Excluding it is not a neutral sensitivity (default rate 9.96% to 12.47%).
- Rejected applicants are absent. Only performance of approved loans can be studied.
- The default-rate drop between FY2008 and FY2011 (21.8% to 3.8%) is NOT VERIFIED as a policy or reporting effect.
- The licence reading ("U.S. Government Works") is an assumption; see [data/raw/README.md](../data/raw/README.md).
- Full list: [docs/limitations.md](limitations.md).

## Commits

The public history has seven commits: three for setup, tooling and data acquisition, then four release commits (foundation and Phase 1 dataset, modelling, application, documentation). Each release commit was checked on its own: lint, format and the test suite pass at every step. See `git log` for hashes.

## Next steps

1. Create the public GitHub repository and push (steps in [deployment.md](deployment.md)). Confirm CI passes on GitHub.
2. Deploy on Streamlit Community Cloud with Python 3.14 and open every page.
3. Optional: a Bayesian run that passes every convergence rule under all three priors (the tight prior of v2 fails bulk ESS); Stage 7 explicit "remaining open" outcome; Stage 11. Decided in Phase 8: the non-converged v1 Bayesian artefact is removed from the application bundle and kept as research evidence. Git history is not rewritten. The five-year-life economics sensitivity was run in Phase 7 (`reports/phase7/five_year_sensitivity/`).
