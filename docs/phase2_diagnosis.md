# Phase 2 diagnosis: out-of-time miscalibration of the baseline

> **Note added in Stage 3 (2026-12-14).** Every model in this diagnosis, v1 and v2 included, still used `TermInMonths`, which was later found to leak the outcome ([limitations.md](limitations.md), item 27). The conclusions about `CollateralInd`, `BusinessAge` and the base-rate shift do not depend on that field and stand. The ROC-AUC values below are inflated by it and are not comparable with Stage 3 results ([model_card.md](model_card.md)).


Every number below comes from a run. Tables: [reports/phase2_diagnosis/](../reports/phase2_diagnosis/). Code: `src/sme_credit/baseline/diagnosis.py`, tests `tests/test_diagnosis.py`.

Labels: **Measured** (a run), **Established** (supported by measured evidence, not a guess), **Hypothesis** (not tested).

## 1. What was wrong

The v1 baseline (`baseline_logistic_v1`, superseded, `reports/phase2_superseded_v1/`) predicted a mean default probability of 21.8% on the primary test window. The observed rate was 3.55%. Its test ROC-AUC was 0.689.

## 2. Checks that ruled out an implementation defect

- **Target (Measured):** an independent recomputation of the five-year charge-off target, written from the rule text rather than imported from `labels.py`, agrees with every one of the 1,203,362 sample rows (0 disagreements). A unit test checks the independent rule against `labels.label_frame` on 400 random loans (0 disagreements).
- **Anomaly rule (Measured, fixed):** the first independent rule did not exclude charge-off dates before disbursement or after the as-of date. The primary policy does exclude them. The rule was corrected and tested.
- **Inference (Measured):** reloading the saved pipeline reproduces the stored probabilities exactly (maximum difference 0.0). The probability column is class 1.
- **Decomposition identity (Measured):** the per-feature contributions plus the intercept reproduce the library's decision function (maximum gap 1.8e-15).

Conclusion (Established): the pipeline and the target are correct. The problem is in the data and the model's assumptions.

## 3. Covariate shift and era-coded features

Approval-year default rates (Measured, `calibration_by_year.csv`): 22% to 28% in approval years 2006–2008, falling to 3–4% from 2012.

**CollateralInd** (Measured, `collateral_default_by_year.csv`):
- Approval years 1995–2003: default rate 56–77% for `Y` against 3–9% for `N`.
- Approval years 2009–2016: about 3% for `Y` against 5–6% for `N`.
- The share of `Y` rises from about 8% (1990s) to 74% (2012–2014).

The association reverses sign between eras. Its timing is recorded as NOT VERIFIED in `docs/feature_availability.md` (row 42). A field that is set after the outcome is partly known would leak the outcome; this is a Hypothesis that the data alone cannot settle.

**BusinessAge** (Measured, `business_age_default_by_year.csv`, `categorical_drift.csv`):
- "Less than 4 years old but at least 3" is 57% of development and about 5% of later windows.
- "Existing or more than 2 years old" is 0% in development and 25–27% in stress.
This points to a change in category coding between eras. The dictionary lists no categories (Established, from `docs/data_dictionary.md`).

**Decomposition (Measured, `logit_decomposition_v1_reference.csv`):** the mean CollateralInd contribution to the log-odds is +0.15 in development, +0.81 in validation and +0.96 on test. That single feature accounts for most of the upward shift.

## 4. Ablation (Measured, `ablation.csv`)

All variants fit on development rows only. Validation is the decision window. Test is shown here only because it was printed during this diagnosis; see section 7.

| Variant | Val ROC-AUC | Val log loss | Test ROC-AUC | Test mean predicted | Test cal. intercept | Test cal. slope | Test Brier |
|---|---|---|---|---|---|---|---|
| v1 reference (both era-coded features) | 0.6757 | 0.3122 | 0.6892 | 21.8% | −2.55 | 0.58 | 0.0877 |
| **v2 (both removed)** | 0.7699 | 0.2227 | 0.7581 | 10.9% | −1.33 | 0.96 | 0.0413 |
| v2 + CollateralInd (sensitivity) | 0.6718 | 0.2959 | 0.7012 | 19.3% | −2.38 | 0.64 | 0.0746 |
| v2 + BusinessAge (sensitivity) | 0.7659 | 0.2461 | 0.7538 | 14.7% | −1.77 | 0.91 | 0.0522 |
| v2, training on FY1991–2003 only (candidate) | 0.7358 | 0.2071 | 0.7358 | 7.4% | −1.18 | 0.83 | 0.0366 |

Reading the table: adding CollateralInd back reproduces most of the v1 failure (test mean 19.3%). BusinessAge matters less. Removing both gives a calibration slope near 1 (0.96), which means the spread of predictions is now right. The level is still too high.

## 5. Benchmarks (Measured, `benchmarks.csv`)

A constant predictor at the development rate (13.02%) scores, on the primary test: Brier 0.0432, log loss 0.2070. The v1 model scored 0.0877 and 0.3057, which is **worse** than that constant. An earlier version of this project's documents said the model beat the constant in every window. That claim was false, and it has been corrected.

The v2 model scores Brier 0.0413 and log loss 0.1786 on test. It beats the development-rate constant, but only by a small margin.

## 6. What remains after removing the era-coded features

- **Level shift (Measured):** the test mean prediction is 10.9% against 3.55% observed. The calibration intercept is −1.33 and the slope is 0.96. Predicted minus observed is +4 to +8 points in every approval year from 2009 to 2016 (`calibration_by_year.csv`).
- **Established:** the remaining error is a base-rate (prior) shift. The default rate fell across the whole book between the crisis-era cohorts and later cohorts. No feature here carries that level.
- **Hypothesis:** the 2006–2008 cohorts reflect a cohort-specific shock, and the later decline may also partly reflect recording or charge-off timing. Neither can be tested with these data.
- **Candidate (Measured):** training on FY1991–2003 only lowers the test bias (mean 7.4%) and improves validation log loss (0.2071 against 0.2227). It discards the 2004–2008 cohorts. Whether to use it is a model-selection decision (section 7).

## 7. Decisions and open issues

- **Protocol caveat:** the ablation and benchmark tables print test metrics. These numbers were seen during the diagnosis, before any final test evaluation. Any further choice must be made on validation only, and the primary test must be treated as used once it has been seen.
- **Feature decision (made, reversible):** CollateralInd and BusinessAge are removed from the primary approval-time feature set until their timing and coding are verified. This is a correction of a feature-definition defect, not a choice that improved the metrics.
- **Training window (not decided):** the FY1991–2003 window improves validation log loss. Choosing it is a major statistical decision (it discards 2004–2008). It is left to the next checkpoint, where it can be compared with other challengers on validation.
- **Not done:** SHAP, calibration on validation (Platt, isotonic), and a rolling-origin validation. These belong to Checkpoint 2.

## 8. Limitations

- Concept drift versus recording change cannot be separated from these data (Hypothesis).
- Nominal dollar amounts are not inflation-adjusted. The median gross approval rises from 80,000 to 108,000 across windows, and the amount coefficients carry that drift. No CPI source has been added.
- ProcessingMethod has the largest unseen-category share in later windows (about 11,000 test rows and 15,500 stress rows, Measured from v1). It is kept.
