# Experiment registry

Generated from `registry.json`. Validation decides. Test is **exploratory**:
FY2012-2014 outcomes were inspected during the Phase 2 diagnosis; reported as exploratory, never used for any decision.

| id | family | status | training window | calibration | val log loss | val ROC-AUC | val Brier | test ROC-AUC (expl.) | test mean pred. (expl.) |
|---|---|---|---|---|---|---|---|---|---|
| baseline_logistic_v1 | logistic | superseded | FY1991-2008 | none | 0.31222 | 0.6757 | 0.08995 | 0.6892 | 0.2177 |
| baseline_logistic_v2 | logistic | superseded | FY1991-2008 | none | 0.22273 | 0.7699 | 0.05744 | 0.7581 | 0.1091 |
| bayes_hierarchical_primary | bayesian_hierarchical_logistic | challenger | FY1991-2003 | isotonic | 0.21319 | 0.6503 | 0.05363 | 0.6062 | 0.0513 |
| bayes_hierarchical_primary_v2 | bayesian_hierarchical_logistic | challenger | FY1991-2003 | isotonic | 0.21319 | 0.6504 | 0.05364 | 0.6064 | 0.0514 |
| hazard_competing_risks | discrete_time_competing_risks_multinomial_logit | challenger | FY1991-2008 | isotonic | 0.21393 | 0.6317 | 0.05353 | 0.5566 | 0.0499 |
| lightgbm_full | lightgbm | champion | FY1991-2008 | isotonic | 0.20969 | 0.6764 | 0.05308 | 0.6073 | 0.0484 |
| lightgbm_primary | lightgbm | challenger | FY1991-2003 | isotonic | 0.21473 | 0.6384 | 0.05389 | 0.6028 | 0.0511 |
| logistic_full | logistic | challenger | FY1991-2008 | isotonic | 0.21217 | 0.6421 | 0.05324 | 0.5862 | 0.0486 |
| logistic_primary | logistic | challenger | FY1991-2003 | isotonic | 0.21471 | 0.6471 | 0.05390 | 0.6068 | 0.0533 |

- **baseline_logistic_v1**: v1: included TermInMonths (outcome leakage, found in Stage 3) and CollateralInd, BusinessAge (era-coded). Metrics not comparable.
- **baseline_logistic_v2**: v2: era-coded features removed but still included TermInMonths (outcome leakage). Uncalibrated. Metrics not comparable.
- **bayes_hierarchical_primary**: banded inputs; state partially pooled; validation metrics out-of-fold calibrated
- **bayes_hierarchical_primary_v2**: Phase 5 reliability re-run of v1 with longer sampling; converged=True; not promoted
- **hazard_competing_risks**: Phase 5: five-year cumulative incidence of charge-off from a discrete-time competing-risks model; same calibration protocol as the champion; not promoted
- **lightgbm_full**: validation metrics are leave-one-year-out calibrated (out of fold)
- **lightgbm_primary**: validation metrics are leave-one-year-out calibrated (out of fold)
- **logistic_full**: validation metrics are leave-one-year-out calibrated (out of fold)
- **logistic_primary**: validation metrics are leave-one-year-out calibrated (out of fold)
