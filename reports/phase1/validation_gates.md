# Phase 1 validation gates

Required gates all passed: **yes**.

| Gate | Check | Required | Result |
|---|---|---|---|
| G01 | sample hash matches manifest | yes | PASS |
| G02 | row count matches manifest | yes | PASS |
| G03 | specification hash matches manifest | yes | PASS |
| G04 | columns match the manifest | yes | PASS |
| G05 | no outcome, post-approval, lender, personal or unverified field | yes | PASS |
| G06 | target is 0 or 1 with no missing values | yes | PASS |
| G07 | source references present and non-negative | yes | PASS |
| G08 | (source_file, source_row) unique in the sample | yes | PASS |
| G09 | window agrees with ApprovalFY for every row | yes | PASS |
| G10 | each approval year lies in exactly one window | yes | PASS |
| G11 | numeric features parse with no missing values | yes | PASS |
| G12 | gross approval is positive | yes | PASS |
| G13 | categorical features have no blank values (explicit levels only) | yes | PASS |
| G14 | FranchiseStatus and NaicsSector have valid levels | yes | PASS |
| G15 | every sample row traces to the provenance file | yes | PASS |
| G16 | no exact source duplicate (later copy) remains in the sample | yes | PASS |
| G17 | every cohort's latest horizon end is on or before the cut-off | yes | PASS |
| G18 | development window meets the maturity limits | yes | PASS |
| G19 | validation window meets the maturity limits | yes | PASS |
| G20 | test window meets the maturity limits | yes | PASS |
| G21 | stress window meets the maturity limits | no | NOT MET (informational) |
| G22 | windows are in time order with no shared approval year | yes | PASS |
| G23 | every window contains both outcome classes | yes | PASS |
