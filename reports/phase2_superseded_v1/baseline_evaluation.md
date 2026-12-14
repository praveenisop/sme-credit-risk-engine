# Baseline evaluation (Phase 2)

Model: `baseline_logistic_v1`. Selected by validation log loss: `0`, class_weight `none`.
Artifact: `baseline_logistic_v1.joblib`, SHA-256 `019bb9991a7cee956a43ff6e7eb98f7fd5aaa1743391a51afd5415f90a0fe1d5`.
Training: development FY1991–FY2008, 858,505 rows, 111,808 defaults.

## Decision threshold

Threshold 0.165206, set on VALIDATION by Youden's J (maximum of sensitivity + specificity − 1). Applied unchanged to the other windows.

## Discrimination and probability quality

Intervals are 95% bootstrap percentiles from 500 replicates. "Row" resamples loans; "cohort" resamples whole approval years. Development is not bootstrapped (training data).

| Window | Rows | Default rate | ROC-AUC (row CI) | PR-AUC (row CI) | Brier (row CI) | Log loss (row CI) | ROC-AUC (cohort CI) |
|---|---|---|---|---|---|---|---|
| development (training, not evidence) | 858,505 | 13.02% | 0.8222 not computed | 0.3805 not computed | 0.09473 not computed | 0.31243 not computed | 0.8222 not computed |
| validation | 120,000 | 5.78% | 0.6757 [0.6697, 0.6819] | 0.1045 [0.1002, 0.1094] | 0.08995 [0.08916, 0.09079] | 0.31222 [0.30998, 0.31450] | 0.6757 [0.6714, 0.6862] |
| test | 120,460 | 3.55% | 0.6892 [0.6820, 0.6966] | 0.0743 [0.0705, 0.0786] | 0.08772 [0.08698, 0.08840] | 0.30566 [0.30381, 0.30747] | 0.6892 [0.6847, 0.6948] |
| stress | 104,397 | 4.24% | 0.6681 [0.6608, 0.6753] | 0.0788 [0.0749, 0.0831] | 0.08887 [0.08805, 0.08968] | 0.30972 [0.30755, 0.31176] | 0.6681 [0.6638, 0.6733] |

Primary out-of-time test is FY2012–FY2014 (3 cohorts). Cohort intervals there are wide because there are only three cohorts. Stress (FY2015–FY2016) is informational: its withheld share is above the Phase 1 limit.

## Confusion matrix at the validation threshold

| Window | TN | FP | FN | TP | Precision | Recall | Specificity | Flagged share |
|---|---|---|---|---|---|---|---|---|
| development (training, not evidence) | 598,815 | 147,882 | 32,426 | 79,382 | 34.93% | 71.00% | 80.20% | 26.47% |
| validation | 58,253 | 54,815 | 1,708 | 5,224 | 8.70% | 75.36% | 51.52% | 50.03% |
| test | 53,756 | 62,427 | 819 | 3,458 | 5.25% | 80.85% | 46.27% | 54.69% |
| stress | 46,849 | 53,118 | 957 | 3,473 | 6.14% | 78.40% | 46.86% | 54.21% |

Precision = TP/(TP+FP). Recall = TP/(TP+FN). Specificity = TN/(TN+FP). Flagged share = (TP+FP)/N.

## Unseen categories (encoded as all zeros, counted, not hidden)

Rows whose categorical level was not in the training data.

| Window | RevolverStatus | ProcessingMethod | BorrState | ProjectState | BusinessType | BusinessAge | FranchiseStatus | CollateralInd |
|---|---|---|---|---|---|---|---|---|
| development (training, not evidence) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| validation | 0 | 207 | 0 | 0 | 0 | 0 | 0 | 0 |
| test | 0 | 11,319 | 0 | 0 | 0 | 0 | 0 | 0 |
| stress | 0 | 15,550 | 0 | 0 | 0 | 0 | 0 | 0 |

## Largest coefficients (association, not causation)

Numeric features are standardised after the log transform, so a coefficient is the change in log-odds per one standard deviation. Categorical coefficients are relative to the dropped reference level of each feature.

| Feature | Coefficient | Odds ratio |
|---|---|---|
| categorical__ProcessingMethod_7a with EWCP | -2.4861 | 0.0832 |
| categorical__ProcessingMethod_Preferred Lenders with EWCP | -1.5312 | 0.2163 |
| categorical__ProcessingMethod_Small Asset Base Line of Credit (CAPLine) | -1.4878 | 0.2259 |
| numeric__TermInMonths | -1.4697 | 0.2300 |
| log_amounts__SBAGuaranteedApproval | -1.3824 | 0.2510 |
| categorical__CollateralInd_Y | +1.2953 | 3.6521 |
| log_amounts__GrossApproval | +1.2354 | 3.4396 |
| categorical__ProcessingMethod_Community Express | +1.1540 | 3.1708 |
| categorical__BusinessType_unknown | +1.0694 | 2.9135 |
| categorical__ProcessingMethod_Builders CAPLine | -0.9991 | 0.3682 |
| categorical__BorrState_AK | -0.8455 | 0.4293 |
| categorical__BusinessAge_Startup, Loan Funds will Open Business | -0.7804 | 0.4582 |
| categorical__ProcessingMethod_Export Express | -0.6887 | 0.5022 |
| categorical__BusinessAge_Less than 4 years old but at least 3 | -0.6599 | 0.5169 |
| categorical__ProcessingMethod_Contract CAPLine | +0.6447 | 1.9053 |
| categorical__ProcessingMethod_Seasonal CAPLine | +0.5311 | 1.7007 |
| categorical__ProcessingMethod_Patriot Express Loans | +0.5215 | 1.6846 |
| categorical__ProjectState_CA | +0.4947 | 1.6400 |
| categorical__BorrState_VI | -0.4592 | 0.6318 |
| categorical__ProjectState_VI | -0.4592 | 0.6318 |

Intercept (log-odds at the reference levels, standardised inputs): -2.2052

## Per-cohort results

| Window | ApprovalFY | Rows | Defaults | Observed rate | Mean predicted | ROC-AUC |
|---|---|---|---|---|---|---|
| development | 1991 | 16,166 | 1,179 | 7.29% | 7.46% | 0.6966 |
| development | 1992 | 20,932 | 1,140 | 5.45% | 6.19% | 0.8376 |
| development | 1993 | 23,163 | 1,100 | 4.75% | 6.03% | 0.8536 |
| development | 1994 | 31,863 | 2,160 | 6.78% | 7.22% | 0.8614 |
| development | 1995 | 48,300 | 4,383 | 9.07% | 9.03% | 0.8610 |
| development | 1996 | 39,455 | 3,457 | 8.76% | 9.75% | 0.8545 |
| development | 1997 | 38,583 | 3,067 | 7.95% | 9.18% | 0.8591 |
| development | 1998 | 35,828 | 2,966 | 8.28% | 9.22% | 0.8481 |
| development | 1999 | 36,901 | 2,916 | 7.90% | 8.89% | 0.8293 |
| development | 2000 | 37,424 | 2,459 | 6.57% | 9.19% | 0.8259 |
| development | 2001 | 37,119 | 2,513 | 6.77% | 9.10% | 0.8259 |
| development | 2002 | 44,864 | 3,035 | 6.76% | 8.81% | 0.8330 |
| development | 2003 | 58,635 | 4,794 | 8.18% | 10.51% | 0.8148 |
| development | 2004 | 70,918 | 6,902 | 9.73% | 11.84% | 0.7908 |
| development | 2005 | 83,987 | 11,947 | 14.22% | 15.98% | 0.7708 |
| development | 2006 | 85,997 | 19,850 | 23.08% | 19.37% | 0.7396 |
| development | 2007 | 87,563 | 24,687 | 28.19% | 21.56% | 0.7180 |
| development | 2008 | 60,807 | 13,253 | 21.80% | 21.31% | 0.7241 |
| validation | 2009 | 36,109 | 3,182 | 8.81% | 19.38% | 0.6862 |
| validation | 2010 | 39,280 | 2,041 | 5.20% | 20.64% | 0.6714 |
| validation | 2011 | 44,611 | 1,709 | 3.83% | 20.36% | 0.6848 |
| test | 2012 | 37,761 | 1,322 | 3.50% | 22.10% | 0.6948 |
| test | 2013 | 38,782 | 1,299 | 3.35% | 21.35% | 0.6888 |
| test | 2014 | 43,917 | 1,656 | 3.77% | 21.85% | 0.6847 |
| stress | 2015 | 52,241 | 2,179 | 4.17% | 21.94% | 0.6733 |
| stress | 2016 | 52,156 | 2,251 | 4.32% | 21.04% | 0.6638 |

Cohort ROC-AUC is shown only where both outcomes occur.
