# Phase 2 teaching report: the baseline logistic regression

> **Correction notice (2026-12-14).** This report describes the superseded v1 baseline. Later work found that (1) `TermInMonths` leaks the outcome ([limitations.md](limitations.md), item 27), (2) `CollateralInd` and `BusinessAge` are era-coded ([phase2_diagnosis.md](phase2_diagnosis.md)), and (3) a statement comparing the model with a constant benchmark was wrong (corrected in section 10). The mathematics in sections 1–9 remains valid. The v1 numbers are kept as a record and are not comparable with Stage 3 results ([stage3_teaching.md](stage3_teaching.md), [model_card.md](model_card.md)).


This report explains the baseline model step by step, with the mathematics and the reasoning behind each choice. The results are in [reports/phase2/](../reports/phase2/). Every number quoted here is taken from a run; each one is labelled as **Measured** (from a run that was executed) or **Assumption** (a stated choice).

Data: US SBA 7(a) loans, approval-time features only, five-year fixed-horizon charge-off label, as set out in [docs/modelling_design.md](modelling_design.md). The results describe US SBA lending. They do not transfer to iwoca or to UK or German lending.

---

## 1. What the model estimates

For one loan with feature vector **x**, the model estimates

    p(x) = P(Y = 1 | X = x)

where Y = 1 means the loan is charged off within five years of its first disbursement, and X is the information known at approval. The label is an *observed proxy*: it is the recorded charge-off, not an audited economic default date.

A probability model is judged on two things. It must **rank** loans (who is riskier than whom), and its **numbers must be right** (a 20% prediction should mean about one loan in five defaults). Sections 5 to 7 cover both.

---

## 2. Logistic regression: the mathematics

### 2.1 The linear score and the logit link

The model computes a linear score, the log-odds:

    η(x) = β₀ + β₁x₁ + β₂x₂ + … + β_k x_k = β₀ + βᵀx

and converts it to a probability with the logistic (sigmoid) function:

    p(x) = 1 / (1 + e^(−η(x)))

Equivalently, the **logit** of the probability is linear in x:

    logit(p) = log( p / (1 − p) ) = η(x)

The odds of default are p/(1−p). A coefficient β_j is the change in the log-odds for a one-unit change in x_j, holding the other features fixed. The **odds ratio** exp(β_j) is the multiplicative change in odds. These are associations learned from the data. They are not causal effects.

### 2.2 Maximum likelihood

For n training loans with labels y_i ∈ {0, 1} and feature vectors x_i, the likelihood is the product of Bernoulli probabilities:

    L(β) = ∏ p_i^(y_i) (1 − p_i)^(1 − y_i)

Maximising L is the same as minimising the **negative log-likelihood**, which is also the **log loss** (section 6.3) summed over loans:

    ℓ(β) = − Σ [ y_i log p_i + (1 − y_i) log(1 − p_i) ]

There is no closed-form solution. The optimiser (here `lbfgs`, a quasi-Newton method) iterates on the gradient

    ∇ℓ(β) = Σ (p_i − y_i) x_i

and stops when the gradient is small. The stopping status is recorded in the metadata as `converged`. A model that did not converge is not used.

### 2.3 Regularisation

With many one-hot categorical columns, unpenalised maximum likelihood can produce unstable coefficients, especially for rare levels. Regularisation adds a penalty on the size of the coefficients:

    minimise over β:   ℓ(β) + (α/2) Σ_j β_j²        (L2, ridge)

- α = 0 gives unpenalised logistic regression.
- Larger α shrinks coefficients toward zero and reduces variance, at the cost of bias.
- In scikit-learn 1.10 the strength is written `alpha`, with `alpha = 1/C`. The default penalty is L2 (`l1_ratio = 0`).

The configuration grid is α ∈ {0, 1, 10, 100}. The choice is made on validation log loss only (section 8). The intercept β₀ is not penalised.

### 2.4 Why the features are scaled

The penalty depends on the size of each coefficient. A feature measured in thousands of dollars would be penalised differently from one measured in months. Numeric features are therefore standardised to zero mean and unit variance (fitted on training data only). Heavy-tailed loan amounts are first transformed with log(1 + x), because a few very large loans would otherwise dominate the scale.

### 2.5 Categorical features

A categorical feature with K levels becomes K − 1 indicator (one-hot) columns. One level is dropped as the **reference**. With an intercept, keeping all K columns makes the design matrix singular (the indicators sum to one), so one level is always dropped. A level never seen in training is encoded as all zeros, which is the reference level. This is a deliberate choice and is counted in the evaluation (the "unseen categories" table), not hidden.

---

## 3. What the features are, and what is excluded

The feature list is in [configs/baseline.toml](../configs/baseline.toml). Every feature is known at approval (see [docs/feature_availability.md](feature_availability.md)).

| Used | Why |
|---|---|
| GrossApproval, SBAGuaranteedApproval (log-transformed), TermInMonths | Loan size and term at approval |
| RevolverStatus, ProcessingMethod, BorrState, ProjectState, BusinessType, BusinessAge, FranchiseStatus, CollateralInd | Approval-time categories. Blanks are an explicit `unknown` level |

| Excluded from the primary baseline | Why |
|---|---|
| NaicsSector | Blank before about FY2001, so it is an era proxy, not an industry effect |
| InitialInterestRate, FixedorVariableInterestInd | Historically incomplete before about FY2010. Planned as a separate post-2009 experiment |
| FranchiseCode | Raw code, replaced by FranchiseStatus (blank is "unknown", never "not franchised") |
| Outcome, post-approval, lender and personal fields | Leakage or privacy (guarded in code and tested) |

The sample file still contains NaicsSector, because the Phase 1 specification lists it. The Phase 2 config excludes it, and the tests check this.

---

## 4. Pipeline design: training and inference are separate

The model is a scikit-learn `Pipeline`:

1. **Cleaning** (`prepare_frame`): selects the schema columns, converts blanks to missing values, and rejects impossible values (negative amounts for log features, infinities, missing columns).
2. **Imputation**: numeric gaps are filled with the training median; categorical gaps become `unknown`.
3. **Scaling and encoding**: fitted on training rows only.
4. **Logistic regression**.

Training calls `fit`. Inference calls `predict_proba` only, and never changes the fitted parameters (tested). The fitted pipeline and its schema are saved as one artifact, with a SHA-256 hash in a metadata file. Loading refuses an artifact whose hash or scikit-learn version does not match (tested).

---

## 5. The data split and what each window is used for

| Window | Approval years | Use |
|---|---|---|
| Development | FY1991–FY2008 | Fit the model |
| Validation | FY2009–FY2011 | Choose α and class weighting; set the decision threshold |
| Primary test | FY2012–FY2014 | Out-of-time evaluation of the chosen model, once |
| Stress | FY2015–FY2016 | Reported separately, informational |

Splits are by approval year, so no cohort is shared between windows. Training code never reads test or stress rows (tested by changing their labels and checking that the fitted coefficients do not change).

**Why out-of-time?** A random split would let the model see loans from the same years as the test loans. Lending conditions, default rates and data quality change over time. A model that works only when test cohorts look like training cohorts has not shown that it will work next year.

---

## 6. Evaluation metrics

For each metric below: the question it answers, its formula, and what to watch for.

### 6.1 ROC-AUC (discrimination)

Question: if I pick one defaulter and one non-defaulter at random, how often does the model give the defaulter the higher risk?

    AUC = P(p(X_defaulter) > p(X_non-defaulter))

Equivalently, the area under the curve of true-positive rate against false-positive rate as the threshold varies. Range 0.5 (random) to 1 (perfect). AUC depends only on the **ranking**, so it does not change when all probabilities are scaled or shifted. It cannot detect miscalibration.

### 6.2 PR-AUC (precision-recall)

Question: how precise are the highest-risk predictions, averaged over recall levels?

    AP = Σ_k (R_k − R_{k−1}) P_k

where P_k and R_k are precision and recall at the k-th threshold. Average precision is the standard PR-AUC estimator. Unlike ROC-AUC, its baseline is the default rate itself. With a default rate of about 6%, a random model has PR-AUC near 0.06, so PR-AUC must be read against the base rate.

### 6.3 Log loss (probability quality)

    LogLoss = −(1/n) Σ [ y_i log p_i + (1 − y_i) log(1 − p_i) ]

Lower is better. It is a **proper scoring rule**: its expected value is minimised only by the true probabilities. It punishes confident wrong predictions heavily. It is used to select the model, because it measures probability quality as well as ranking.

### 6.4 Brier score (probability quality)

    Brier = (1/n) Σ (p_i − y_i)²

Mean squared error of the probabilities. Lower is better; 0 is perfect. It is also a proper scoring rule, but it is less sensitive than log loss to very small probabilities, which matter for a rare event.

For reference, a model that always predicts the base rate π has Brier score π(1 − π). This gives a baseline to compare against.

### 6.5 Calibration: intercept and slope

Question: do the probabilities have the right level and spread?

Fit the recalibration regression

    logit( y ) ≈ a + b · logit( p̂ )

on the evaluation rows, with no penalty.

- **Calibration intercept a**: 0 means the average level is right. Negative means the model over-predicts on average ("calibration-in-the-large").
- **Calibration slope b**: 1 means the spread is right. Below 1 means predictions are too extreme (overconfident). Above 1 means too timid.

This is a diagnostic. In Phase 2 nothing is recalibrated. Recalibration (Platt scaling, isotonic regression) is Phase 4, and will be fitted on validation only.

### 6.6 Reliability diagram

Sort loans by predicted probability and split them into bins of equal size (deciles). In each bin, plot the **mean predicted probability** (x) against the **observed default rate** (y). Points on the diagonal are well calibrated. Error bars are Wilson intervals (section 9).

Binning limits the diagram: bins of equal count have different widths, and the observed rate in a bin depends on the bin edges. The diagram is a visual diagnostic, not a formal test.

### 6.7 Confusion matrix and threshold metrics

A probability becomes a decision only after a threshold t:  flag the loan if p̂ ≥ t.

|  | Actual default (y=1) | Actual repaid (y=0) |
|---|---|---|
| Flagged (p̂ ≥ t) | TP | FP |
| Not flagged | FN | TN |

- Precision = TP / (TP + FP): of the flagged loans, the share that defaulted.
- Recall (sensitivity) = TP / (TP + FN): of the defaulters, the share flagged.
- Specificity = TN / (TN + FP): of the repaid loans, the share not flagged.

Precision depends on the default rate; recall and specificity do not.

### 6.8 Threshold selection (Youden's J)

Youden's J = sensitivity + specificity − 1 = TPR − FPR. The threshold that maximises J is chosen **on validation only**. It treats false positives and false negatives as equally costly, which is an assumption. The cost-based threshold (Phase 9) depends on loss-given-default and business costs that this project does not yet have.

---

## 7. Why class weighting is tested, and what to expect

Class weighting (`class_weight="balanced"`) multiplies each loss term by a weight, so that defaulters and repaid loans count equally, as if the default rate were 50%. This is a common habit with rare events.

It changes the **intercept**. If the weighted model is used as a probability model, every probability is pushed upward. This was expected: class weighting trades probability accuracy for an easier decision problem. Ranking can also change, because the fitted coefficients change. The experiment tests this directly. The class-weighted candidates were not chosen, because validation log loss penalised them.

---

## 8. Model selection and the threshold: rules

1. Fit each grid candidate on development rows.
2. Score validation rows. Choose the candidate with the lowest **validation log loss**.
3. Set the threshold on validation (Youden's J) for that candidate.
4. Apply the chosen model and threshold, unchanged, to test and stress.

Development metrics are reported but not used for choices. They are on training data, so they are not evidence of generalisation.

---

## 9. Uncertainty: bootstrap intervals

A confidence interval says how much an estimate would vary across samples. The **bootstrap** approximates this by resampling the data with replacement, recomputing the metric each time, and taking the 2.5th and 97.5th percentiles of the results.

Two schemes are used:

- **Row bootstrap:** resample loans. This ignores that loans approved in the same year share economic conditions, so it understates uncertainty.
- **Cohort bootstrap:** resample whole approval years. This respects within-cohort dependence, but with only three cohorts in the test window the interval is very wide.

The true uncertainty lies between the two. Both are reported, and neither is a formal guarantee.

**Wilson score interval** (used for reliability bins and cohort default rates): for k events in n trials, the interval centred on the adjusted proportion is more reliable than the normal approximation when k is small or p is near 0 or 1.

---

## 10. Results

All numbers below are **Measured** by `sme_credit.baseline.train` and `sme_credit.baseline.evaluate` (commands and outputs in `reports/phase2/`). Intervals are 95% row-bootstrap percentiles (500 replicates), except where stated.

### 10.1 Model selection (validation only)

Candidates were fitted on development rows and compared on validation log loss ([reports/phase2/model_comparison.md](../reports/phase2/model_comparison.md)):

| Candidate | Validation log loss | Validation calibration intercept |
|---|---|---|
| alpha = 0 (unpenalised), no class weight | **0.31222** (selected) | -2.02 |
| alpha = 1, no class weight | 0.31285 | -2.03 |
| alpha = 10, no class weight | 0.31340 | -2.02 |
| alpha = 100, no class weight | 0.31488 | -2.03 |
| alpha = 0 to 100, balanced class weight | 0.9979 to 1.0129 | about -3.05 |

The regularisation strengths differ by less than 0.003 in log loss. The balanced-weight candidates are far worse, and their intercept shift is the expected effect of section 7. Their ROC-AUC on validation is also lower (0.642 to 0.645, against 0.673 to 0.676), so the reweighting hurt ranking as well.

### 10.2 Results by window (selected model, threshold 0.165206 from validation)

| Window | Rows | Default rate | ROC-AUC | PR-AUC | Brier | Log loss |
|---|---|---|---|---|---|---|
| Development (training, not evidence) | 858,505 | 13.02% | 0.8222 | 0.3805 | 0.09473 | 0.31243 |
| Validation | 120,000 | 5.78% | 0.6757 [0.6697, 0.6819] | 0.1045 [0.1002, 0.1094] | 0.08995 [0.08916, 0.09079] | 0.31222 [0.30998, 0.31450] |
| Primary test (FY2012–14) | 120,460 | 3.55% | 0.6892 [0.6820, 0.6966] | 0.0743 [0.0705, 0.0786] | 0.08772 [0.08698, 0.08840] | 0.30566 [0.30381, 0.30747] |
| Stress (FY2015–16, informational) | 104,397 | 4.24% | 0.6681 [0.6608, 0.6753] | 0.0788 [0.0749, 0.0831] | 0.08887 [0.08805, 0.08968] | 0.30972 [0.30755, 0.31176] |

Reading these numbers:
- **Discrimination falls out of time.** In-sample ROC-AUC is 0.82. On validation it is 0.68, and on the primary test 0.69. The model ranks loans much less well on later cohorts than on the data it was fitted to.
- **PR-AUC is read against the base rate.** On the test window the base rate is 3.55%, and PR-AUC is 0.074, about twice the base rate. That is useful lift, but modest.
- **Probability quality is poor out of time.** Log loss and Brier score are not useful in isolation. **[Corrected 2026-12-14]** A constant prediction equal to the development default rate (13.02%) scores log loss 0.38683 and Brier 0.11327 on *development* rows only. On the primary test window the same constant scores log loss 0.20695 and Brier 0.04322, both **better** than this v1 model (0.30566 and 0.08772). The earlier text said the model beat the constant in every window; that was wrong. Ranking carried some information, but the probability level was so wrong that a constant was a better probability forecast.

### 10.3 Calibration (diagnostic, not corrected)

| Window | Mean predicted | Observed rate | Calibration intercept [95% CI] | Calibration slope [95% CI] |
|---|---|---|---|---|
| Development | 13.02% | 13.02% | 0.004 | 1.002 |
| Validation | 20.15% | 5.78% | -2.02 [-2.06, -1.99] | 0.53 [0.51, 0.55] |
| Primary test | 21.77% | 3.55% | -2.55 [-2.59, -2.51] | 0.58 [0.56, 0.62] |
| Stress | 21.49% | 4.24% | -2.39 [-2.43, -2.35] | 0.54 [0.52, 0.57] |

The in-sample fit is well calibrated: mean prediction 13.02% against 13.02% observed, intercept 0.004, slope 1.002. The out-of-time windows are not. The model predicts about 6.1 times the observed rate on the primary test (21.8% against 3.55%; an earlier version of this sentence said 3.6 times, which was wrong). The slope of 0.55 to 0.58 shows that the predictions are also too spread out. The reliability diagram ([figures/reliability_diagrams.png](../reports/phase2/figures/reliability_diagrams.png)) shows the same picture: development lies on the diagonal, and the later windows lie well below it at every predicted level.

This is a material finding, and it is not a pipeline defect. The in-sample calibration is near perfect, and the same code gives the same result on every window. The likeliest explanation is a shift in the outcome process between cohorts: the observed default rate falls from about 13% in development to 6% on validation and 4% on the test window (the per-cohort table in `reports/phase2/baseline_evaluation.md` shows the year-by-year pattern). A model fitted to 1991–2008 carries that period's level forward. Whether the shift reflects real credit conditions, changes in recording practice, or the composition of the approvals cannot be determined from these data. This is hypothesis, not tested here. Phase 4 (recalibration on validation) and Phase 5 (cohort stability and ablations) are where it gets examined.

### 10.4 Decision at the validation threshold

| Window | TP | FP | FN | TN | Precision | Recall | Specificity |
|---|---|---|---|---|---|---|---|
| Validation | 5,224 | 54,815 | 1,708 | 58,253 | 8.70% | 75.36% | 51.52% |
| Primary test | 3,458 | 62,427 | 819 | 53,756 | 5.25% | 80.85% | 46.27% |
| Stress | 3,473 | 53,118 | 957 | 46,849 | 6.14% | 78.40% | 46.86% |

The threshold flags about half the loans (50% on validation, 55% on test) to catch 75% to 81% of defaulters. That is a poor operating point for a credit decision, and it shows why Youden's J is only a placeholder. A cost-based threshold (Phase 9) needs loss and business assumptions the project does not yet have.

### 10.5 Coefficients (association, not causation)

The largest effects are the approval-time categories and loan size and term. For example, the processing method "7a with EWCP" has odds ratio 0.08 against the reference level, and `CollateralInd = Y` has odds ratio 3.65. **[Superseded]** `CollateralInd` was later found to be era-coded (its association with default reverses between eras), so this odds ratio describes the development period, not a stable risk effect. The full table is in [reports/phase2/baseline_evaluation.md](../reports/phase2/baseline_evaluation.md) and [reports/phase2/coefficients.csv](../reports/phase2/coefficients.csv).

**Known problem with the coefficients.** `BorrState = VI` and `ProjectState = VI` have identical coefficients (-0.4592). The two indicators are identical in every development row (both are 1 on the same loans), so the unpenalised model (alpha = 0) cannot separate them. Predictions are unaffected, because only their sum enters the score, but the two coefficients must not be read as separate effects. A regularised fit (alpha > 0) should make the pair identifiable, but this has not been checked. alpha = 0 was selected by the pre-declared rule, and this report does not change that selection.

### 10.6 What this baseline does and does not show

- It shows that a regularised logistic regression on approval-time fields ranks loans with AUC 0.67 to 0.69 out of time, and that most of its probability error is a level shift.
- It does not show that the model is ready for use. Its probabilities are about three to four times too high on the test window, and its operating point flags half the book.
- It does not show that the shift is permanent or that it would persist after recalibration. Those are the next questions.

---

## 11. Limitations of this baseline

- The out-of-time windows have default rates of 3.6% to 5.8%, against 13% in development. The model's level does not carry across this shift (section 10.3). Whether the shift reflects real risk or the data (for example, recording practice) cannot be determined from these data.
- Unpenalised coefficients are not unique for the collinear `BorrState`/`ProjectState` pair (section 10.5). Interpret coefficients only together with their regularised counterparts.
- The primary test has only three approval-year cohorts, so cohort-level intervals are wide.
- Recorded charge-offs are observed proxies. Recovery and timing are not modelled.
- SBA 7(a) lending is US lending. Results do not transfer directly to iwoca or to UK or German SME lending.
- Only approved loans are in the data. Rejected applicants are absent, so the model cannot be used to judge applicants the lender declined.
- This is not an IFRS 9 model and does not claim IFRS 9 compliance.
