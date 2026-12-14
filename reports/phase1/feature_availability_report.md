# Feature availability report (Phase 1)

Baseline features (from `configs/modelling.toml`). Decision matrix with evidence and
leakage review: `docs/feature_availability.md`.

| Feature | Type | Distinct levels | Blank rows | Note |
|---|---|---|---|---|
| GrossApproval | numeric | 27,874 | 0 |  |
| SBAGuaranteedApproval | numeric | 48,238 | 0 |  |
| TermInMonths | numeric | 412 | 0 |  |
| RevolverStatus | categorical | 2 | 0 |  |
| ProcessingMethod | categorical | 24 | 0 |  |
| NaicsSector | categorical | 25 | 0 | NAICS unknown (era proxy: blank before FY2001) |
| BorrState | categorical | 62 | 0 |  |
| ProjectState | categorical | 61 | 0 |  |
| BusinessType | categorical | 4 | 0 |  |
| BusinessAge | categorical | 9 | 0 |  |
| FranchiseStatus | categorical | 2 | 0 | franchise code blank, kept as unknown (not non-franchised) |
| CollateralInd | categorical | 3 | 0 |  |

Excluded from the primary baseline: InitialInterestRate, FixedorVariableInterestInd
(historically incomplete), FranchiseCode (raw code; replaced by FranchiseStatus), and
all outcome, post-approval, lender and personal fields (see `sme_credit.dataset`).
