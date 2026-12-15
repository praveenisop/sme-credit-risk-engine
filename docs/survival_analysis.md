# Survival and competing-risks analysis

Phase 5, workstream C. Code: `src/sme_credit/survival/`. Outputs:
`reports/phase5/survival/`. Run: `uv run --locked python -m sme_credit.survival.run`.

This analysis uses public US SBA 7(a) data. It makes no claim about UK or German SME
lending or about any lender's portfolio, and it is not an IFRS 9 lifetime
expected-credit-loss model.

## 1. Why a time-to-event view

The five-year classifier answers one question: charge-off within five years, yes or
no. Lending decisions also need **when**: a loan that repays early stops earning,
and horizons other than five years matter for pricing and for IFRS 9-*style*
lifetime views. A time-to-event
model gives a cumulative PD for every horizon from one set of hazards.

## 2. Definitions

| Item | Definition |
|---|---|
| Time origin | `FirstDisbursementDate`, the same origin as the five-year label |
| Time scale | Calendar loan years. Interval *k* = (start + (k−1) years, start + k years], computed with `pandas.DateOffset`, the same arithmetic as the label. An event on the start date falls in interval 1. |
| Event 1: default | `ChargeOffDate`. An **observed proxy**: charge-off is an accounting event that follows delinquency by an unknown lag. |
| Event 2: repayment | `PaidInFullDate`. A recorded date with known batch effects (section 5). |
| Censoring | A loan with neither event is observed for every complete interval before the data date (`AsOfDate`). Administrative censoring after 10 years. |
| Invalid timing | A paid-in-full or charge-off date that is missing or before the start date. The loan is excluded from timing analyses and counted, never imputed. |
| Cancellations (`CANCLD`) | Never disbursed, so no exposure; outside the risk set. Cancellation is not modelled as a competing event: there is no exit date (`docs/limitations.md`). |

## 3. Estimators

**Nonparametric (Aalen–Johansen form, discrete time).** For interval *k*, with
*n_k* loans at risk, *d_k* defaults and *r_k* repayments:

- h_d(k) = d_k / n_k and h_r(k) = r_k / n_k;
- S(k) = Π_{j≤k} (1 − h_d(j) − h_r(j));
- the cumulative incidence of default is F_d(H) = Σ_{k≤H} S(k−1) h_d(k).

When repayment competes, 1 − S(H) is the probability of *any* exit, not of default.
Using a Kaplan–Meier estimator that treats repayment as censoring would overstate
the PD. Censored loans leave the risk set after their last observed interval, so
they are never counted as non-defaults.

**Regression (discrete-time competing risks).** A multinomial logit on loan-year
rows (one row per loan per interval at risk). The outcome is none, default or
repayment. The model has duration dummies per event type (the baseline hazards)
and the champion's eight approval-time features with the same cleaning and
encoding. It is L2-penalised (alpha = 1) and trained on FY1991–2008, the champion's
training window. Covariate effects are constant over duration (**Assumption**:
proportional odds per cause). An unseen category is encoded as the reference
level.

**Calibration and comparison.** The model's five-year cumulative incidence is
calibrated with the champion's protocol (method chosen by leave-one-approval-year-
out log loss within FY2009–2011, then refitted on all of validation). It is scored
in the internal validation alongside the champion, with paired block-bootstrap
differences.

**Uncertainty.** Nonparametric CIFs carry 95% percentile intervals from 500
block-bootstrap replicates that resample approval months within approval year.

## 4. Populations

- **Primary**: the Stage 3 modelling sample. It holds resolved loans (paid in full or
  charged off) with a complete five-year horizon. Every loan has an observed exit,
  so there is no censoring before ten years and the five-year CIF must equal the
  label rate. This identity is checked in `label_identity_check.csv`.
- **Sensitivity**: primary plus `EXEMPT` loans (outcome withheld under FOIA
  Exemption 4) from the same approval years. They are right-censored at the data
  date (**Assumption**: event-free until then, consistent with the dictionary's
  wording "disbursed but not cancelled, paid in full or charged off").
- **Selection at long horizons.** For recent approval years, a ten-year horizon is
  not reached by the data date. The resolved-only primary population is then
  selected towards early exits. Horizons where under 99.9% of loans have calendar
  follow-up are flagged `interpretable = False` and not plotted.

## 5. What the data cannot support

- **Repayment timing before 2005.** A large share of paid-in-full dates fall on two
  batch dates in 2005, and most fall on month ends
  (`pif_timing_quality.csv`). Repayment hazards for FY1991–2004 cohorts are
  therefore not loan-level event timing. They are reported but not interpreted. The
  default CIF in the primary population does not depend on repayment dates,
  because there is no censoring before ten years.
- **Cancellation as a competing event**: no exit date.
- **Economic default timing**: only charge-off dates.
- **Recoveries after charge-off**: not in the data.

## 6. Results (Measured)

All figures are from `reports/phase5/survival/` (run:
`uv run --locked python -m sme_credit.survival.run`; the recorded run took 458 s,
`runtime_seconds` in `summary.json`). Intervals are
95% approval-month block-bootstrap intervals (500 replicates).

**Label consistency.** For loans with valid timing, the nonparametric five-year
CIF equals the five-year label rate in every window (max absolute difference
7e-18, i.e. floating-point zero; `label_identity_check.csv`). This confirms that
the interval arithmetic and the label agree. 612 loans (all paid in full; 569 in
development) have a repayment date before disbursement and are excluded from
timing analyses.

**Cumulative incidence of charge-off** (primary population,
`nonparametric_cif.csv`):

| Window | 1 year | 3 years | 5 years | 7 years | 10 years |
|---|---|---|---|---|---|
| Development FY1991–2008 | 0.29% | 6.21% | 13.03% [12.68, 13.38] | 16.63% | 19.03% |
| Validation FY2009–11 | 0.13% | 3.10% | 5.78% [5.42, 6.14] | 8.21% | 9.64% |
| Test FY2012–14 (exploratory) | 0.07% | 1.49% | 3.55% [3.44, 3.65] | 5.06% | not interpretable |
| Stress FY2015–16 (descriptive) | 0.08% | 2.10% | 4.24% [4.11, 4.37] | not interpretable | not interpretable |

"Not interpretable" means that under 99.9% of the window's loans have calendar
follow-up to that horizon, so the resolved-only population is selected.

**Withheld outcomes.** Adding `EXEMPT` loans censored at the data date lowers the
five-year CIF slightly: validation 5.78% → 5.68%; test 3.55% → 3.42%; stress
4.24% → 3.96% (`EXEMPT` share 6.8%) (`exempt_sensitivity.csv`). This rests on the
stated Assumption.

**Repayment-date quality.** In the development window, 276,266 of 684,529
paid-in-full dates (40.4%) fall on the two 2005 batch dates and 95.8% fall on a
month end. Later windows have no batch dates but 99–100% month-end dates
(`pif_timing_quality.csv`). Repayment incidence is therefore reported, not
interpreted.

**Competing-risks regression** (trained FY1991–2008, 858,505 loans, 5,635,031
loan-year rows, converged in 81 iterations). In-sample, predicted and observed
CIFs agree at every horizon (e.g. 5 years 13.09% vs 13.03%). Out of time the raw
model predicts the development-era level (5-year mean 14.8% in validation against
5.8% observed): the same base-rate shift the champion has. Horizon-specific
ROC-AUC (raw scores, 95% intervals from 500 approval-month block-bootstrap
replicates, `model_cif_vs_observed.csv`). The number of loans with a default by
each horizon is shown because the one-year estimates rest on few events:

| Window | 1 year | 2 years | 3 years | 5 years | 10 years |
|---|---|---|---|---|---|
| Validation | 0.663 [0.609, 0.710], n=156 | 0.735 [0.718, 0.754], n=1,575 | 0.723 [0.709, 0.736], n=3,714 | 0.659 [0.649, 0.670], n=6,932 | 0.580 [0.572, 0.587], n=11,569 |
| Test (exploratory) | 0.731 [0.678, 0.780], n=84 | 0.659 [0.640, 0.678], n=717 | 0.611 [0.598, 0.626], n=1,791 | 0.559 [0.548, 0.569], n=4,277 | 0.524 [0.517, 0.532], n=7,340 |
| Stress (descriptive) | 0.755 [0.702, 0.811], n=82 | 0.634 [0.615, 0.656], n=835 | 0.586 [0.573, 0.600], n=2,195 | 0.555 [0.545, 0.564], n=4,430 | 0.512 [0.505, 0.520], n=7,688 |

The AUC is lower at 5 and 10 years than at 2 years in validation, and the intervals
do not overlap. The 1-year intervals are about 0.10 wide and
rest on 82–156 events. The data therefore show a decline in ranking between 2 and
10 years in the out-of-time windows, and the 1-year figures are not precise enough
to support any claim about early defaults. The development window is in-sample and
has no interval.

**Comparison with the five-year classifier.** After the champion's calibration
protocol (isotonic chosen by leave-one-year-out log loss, 0.2139), the five-year
cumulative PD scores: validation ROC-AUC 0.632, log loss 0.2139; test 0.557,
0.1557; stress 0.551, 0.1772. The champion (`lightgbm_full`) scores validation
0.676 and 0.2097; test 0.607 and 0.1538; stress 0.607 and 0.1743. The paired differences with intervals
are in `docs/validation_report.md`. The hazard model is a **challenger, not
promoted**: it is worse at the five-year horizon the champion targets.

**Sensitivity: does the 2005 repayment batch explain the weaker out-of-time
ranking?** This is an *exploratory* analysis, not a pre-registered test. It was
chosen after the test-window results had been inspected, so no result here
confirms or refutes the explanation. The refit uses FY2005–2008 approvals (318,354
loans), where 0.3% of repayment dates are batch dates, against FY1991–2008 (858,505
loans), where 40.4% are. Five-year ROC-AUC is 0.646 / 0.551 / 0.560 (validation /
test / stress) against 0.659 / 0.559 / 0.555
(`training_window_sensitivity.csv`). The differences are small, have no intervals,
and are confounded: the refit changes the era and cuts the sample by about 63%. The
check finds no evidence that the batch dates drive the result. It does not show
that they do not.

A possible explanation that is **not tested** is that covariate effects are constant
over loan age while the measured ranking changes with horizon. Duration-varying
effects would be the next experiment.

## 7. What this adds and what it does not

- Measured: cumulative PD at 1–10 years by cohort with intervals; a consistency
  check showing the five-year CIF equals the label rate; and horizon-specific ROC-AUC
  with intervals, which show ranking that is lower at 5–10 years than at 2 years in
  the out-of-time windows.
- Not delivered: a better five-year ranker; a usable repayment-timing model (the
  data's repayment dates do not support one); cancellation as a competing event; an
  IFRS 9 lifetime ECL (no staging, discounting, amortising EAD or forward-looking
  scenarios).
- Limitations: one-year estimates rest on few events; the development-window AUCs
  have no interval; the training-window check is exploratory; the test window was
  inspected before this work.
