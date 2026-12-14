# Responsible use

This project is a **learning and portfolio demonstration** of credit-risk modelling methods. Read this before using any part of it.

## What it is

- A five-year probability-of-default (PD) model for **US SBA 7(a)** loans, built on the public FOIA loan file, with calibration, explanations, a Bayesian challenger and an expected-loss calculator.
- A record of method: leakage screening, temporal validation, calibration, monitoring, and keeping the PD separate from the lending decision.

## What it is not

- **Not a credit decision system.** Do not use it to approve, price or decline real applicants. The app accepts only synthetic inputs.
- **Not validated for any lender's portfolio**, including UK or German SME lending. The population, guarantee scheme, products, law and economic cycle all differ (limitations item 33).
- **Not IFRS 9.** There is no staging, no lifetime or 12-month expected credit loss, no forward-looking macroeconomic scenarios, no discounting and no economic LGD. "Expected loss" here is PD × severity proxy × exposure under labelled assumptions.
- **Not production software.** There is no access control, audit logging, data feed, model-risk governance sign-off or independent validation.

## Evidence labels

Every number in the documents and the app is one of:

| Label | Meaning |
|---|---|
| Measured | Produced by a pipeline run on the SBA data (the source file is named). |
| Assumption | A stated input, such as interest rate, costs, CCF, guarantee honoured or scenarios. |
| Illustrative | A synthetic example, such as the borrower entered in the app. |
| Simulated | Assumptions applied to observed outcomes (for example simulated realised profit). |
| Hypothesis | A suggested explanation not yet tested (for example the cause of the `TermInMonths` leak). |

## Known weaknesses a reviewer should weigh

1. **Modest ranking power.** Exploratory test ROC-AUC is about 0.61. The inputs are limited to loan attributes known at approval.
2. **Moving base rate.** Calibration fitted on FY2009–11 over-predicts later cohorts.
3. **The test window was inspected** during diagnosis. It is reported as exploratory, not as an untouched holdout.
4. **The LGD and EAD inputs are proxies or assumptions.**
5. **The Bayesian challenger has not fully converged** (R-hat up to 1.027), so its intervals are approximate.
6. **Charge-off dates are an observed proxy** for default timing.
7. **Approved loans only.** Rejected applicants are not in the data, so there is no reject inference.

## Fairness and protected characteristics

The model uses no personal characteristics of borrowers. It does use **state**, which can correlate with protected characteristics and local economic conditions. No fairness analysis has been carried out. Any real use would need one, together with the legal review required in the relevant jurisdiction.

## Data and privacy

- The SBA file is public, but it contains borrower names and addresses.
- The repository holds **no loan-level data**: raw, interim and processed data are gitignored, and privacy tests enforce this.
- Published tables are aggregates (at most 159 rows), and segments with fewer than 500 loans are suppressed.
- The two bundled model files contain only parameters, which tests check.

Full list of limitations: [limitations.md](limitations.md).
