# Missingness report (Phase 1)

Counts are in the modelling sample (1,203,362 rows). Blank values in
categorical fields are coded as the explicit level `unknown` and are not counted as
missing. The table of blanks below therefore lists fields that stay blank.

## Blank values left in the sample (after explicit coding)

| Feature | Blank rows |
|---|---|
| GrossApproval | 0 |
| SBAGuaranteedApproval | 0 |
| TermInMonths | 0 |
| RevolverStatus | 0 |
| ProcessingMethod | 0 |
| NaicsSector | 0 |
| BorrState | 0 |
| ProjectState | 0 |
| BusinessType | 0 |
| BusinessAge | 0 |
| FranchiseStatus | 0 |
| CollateralInd | 0 |

## Unknown levels by window (from approval-year tallies)

Rows in each window, and how many have an explicit unknown level:

| Window | Rows | NAICS unknown | Interest rate blank | Franchise unknown |
|---|---|---|---|---|
| development | 986,078 | 203,847 | 986,078 | 926,960 |
| validation | 141,998 | 2 | 4,655 | 134,891 |
| test | 142,815 | 1 | 0 | 132,268 |
| stress | 127,535 | 0 | 0 | 115,469 |

## Reading these counts

- NAICS unknown is concentrated in early approval years (an era proxy). It is a
  candidate feature, evaluated with and without.
- Interest rate is blank for historically incomplete years. It is **excluded** from the
  primary baseline and is planned for a separate post-FY2010 experiment.
- Franchise blank is coded `unknown`. It is never read as "not franchised".
