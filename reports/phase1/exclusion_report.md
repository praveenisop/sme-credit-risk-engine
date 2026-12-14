# Exclusion report (Phase 1)

Every source row has exactly one status (see `sme_credit.reconcile`). Counts are for
the full source file, all approval years.

Source rows: 1,976,761. Sum of statuses: 1,976,761.

| Status | Rows |
|---|---|
| excluded_not_exposed | 267,150 |
| excluded_unknown_status | 0 |
| excluded_no_start_date | 1,795 |
| excluded_horizon_incomplete | 252,202 |
| excluded_outcome_withheld | 84,377 |
| excluded_chargeoff_no_date | 56 |
| excluded_chargeoff_after_asof | 5 |
| excluded_chargeoff_before_start | 4 |
| included_outside_windows | 167,468 |
| excluded_exact_duplicate | 341 |
| excluded_nonpositive_approval | 1 |
| kept_development | 858,505 |
| kept_validation | 120,000 |
| kept_test | 120,460 |
| kept_stress | 104,397 |

## Duplicates: three populations, stated explicitly

The duplicate summary and the manifest used to mix these. Each population is now named.

| Population | Exact later copies |
|---|---|
| All source rows | 1,923 |
| Labels-included, all approval years | 426 |
| Labels-included, inside the modelling windows (removed from sample) | 341 |
| Labels-included, outside the windows (never in sample) | 85 |

The earlier figure of 426 exact removals was the all-years total. The sample removed 341; the other 85 were in FY2017+ cohorts that are not modelled.

## Disbursement dates after the cut-off

Rows whose FirstDisbursementDate is later than their AsOfDate (measured in all approval years):
6. By approval year: FY2003: 1, FY2025: 1, FY2026: 4.
Their statuses: excluded_horizon_incomplete: 6. None can enter the sample,
because the horizon must end on or before AsOfDate.

Ambiguous matches are **not** removed. They are only reported:
match-only-after-identifier-removal and quasi-key repeats remain in the sample
(see `docs/modelling_design.md`, section B).

## Invalid approval records

Non-positive GrossApproval in the labels-included population:
1 row(s). Excluded by the spec.

## Reconciliation checks

| Check | Left | Right | Passed |
|---|---|---|---|
| source_rows_equal_status_total | 1976761 | 1976761 | True |
| labels_included_equal_included_statuses | 1371172 | 1371172 | True |
| labels_excluded_not_exposed_equal_status | 267150 | 267150 | True |
| labels_excluded_unknown_status_equal_status | 0 | 0 | True |
| labels_excluded_no_start_date_equal_status | 1795 | 1795 | True |
| labels_excluded_horizon_incomplete_equal_status | 252202 | 252202 | True |
| labels_excluded_outcome_withheld_equal_status | 84377 | 84377 | True |
| labels_excluded_chargeoff_no_date_equal_status | 56 | 56 | True |
| labels_excluded_chargeoff_after_asof_equal_status | 5 | 5 | True |
| labels_excluded_chargeoff_before_start_equal_status | 4 | 4 | True |
| exact_later_copies_equal_duplicate_summary | 1923 | 1923 | True |
| kept_rows_equal_sample_output_rows | 1203362 | 1203362 | True |
| exact_removed_from_sample_equal_manifest | 341 | 341 | True |
| exact_in_labels_included_all_years_equal_manifest | 426 | 426 | True |
| nonpositive_included_equal_manifest | 1 | 1 | True |

All checks passed: **True**.
