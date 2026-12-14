# Temporal split report (Phase 1)

Split rule: by ApprovalFY, every cohort in exactly one window. Windows are disjoint and
ordered in time:
development -> validation -> test (primary out-of-time) -> stress (separate).

| Window | Approval years | FYs | Rows | Defaults | Default rate | Wilson 95% (%) | Censored share | Withheld share | Maturity |
|---|---|---|---|---|---|---|---|---|---|
| development | FY1991-FY2008 | 18 | 858,505 | 111,808 | 13.024% | [12.95, 13.09] | 0.000% | 0.541% | pass |
| validation | FY2009-FY2011 | 3 | 120,000 | 6,932 | 5.777% | [5.65, 5.91] | 0.002% | 1.655% | pass |
| test | FY2012-FY2014 | 3 | 120,460 | 4,277 | 3.551% | [3.45, 3.66] | 0.008% | 3.684% | pass |
| stress | FY2015-FY2016 | 2 | 104,397 | 4,430 | 4.243% | [4.12, 4.37] | 0.025% | 6.781% | NOT MET |

Maturity limits are assumptions from `configs/modelling.toml`: censored share
<= 0.001, withheld share <= 0.05.
The stress window is reported as informational: its withheld share is above the limit,
so it is not used for model selection or as a required gate.

Cohort horizon check (sample rows only): 26 of 26 cohorts have every horizon end on or before the cut-off.
