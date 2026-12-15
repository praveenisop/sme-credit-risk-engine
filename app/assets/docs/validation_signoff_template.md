# Validation sign-off template

**Status: TEMPLATE. Unsigned.** No independent reviewer has signed off any model in
this repository. The template shows what a sign-off would need to record. A
completed copy would be kept outside version control or as a signed release
artefact.

This is a learning project on public US SBA 7(a) data. Signing this template would
not make a model fit for credit decisions, provisioning, capital or any lender's
portfolio. It would not constitute IFRS 9 compliance or regulatory approval.

## 1. Identification

| Item | Value |
|---|---|
| Model ID | e.g. `lightgbm_full` |
| Model artefact SHA-256 | from `reports/phase5/monitoring/versions.json` |
| Git commit of the validated code | from `versions.json` (`git_commit`); working tree must be clean |
| Modelling-sample SHA-256 | from `data/processed/sba_7a_modelling_sample.manifest.json` |
| Configuration hashes | from `versions.json` (`config_sha256`) |
| Validation report | `docs/validation_report.md`, generated on (date) |
| Intended use | e.g. research and teaching on public data |
| Prohibited uses | as in `docs/responsible_use.md` |

## 2. Evidence reviewed (tick each, with the file inspected)

- [ ] Data gates and target definition (report section 1)
- [ ] Feature availability and leakage screen (section 2)
- [ ] Sampling, censoring and withheld outcomes (section 3)
- [ ] Discrimination with block-bootstrap intervals and paired differences (section 4)
- [ ] Calibration: CITL, slope, reliability, segment calibration, Brier skill (section 5)
- [ ] Stability: yearly metrics, drift, training-window sensitivity (section 6)
- [ ] Uncertainty, including the Bayesian sampler diagnostics (section 7)
- [ ] Limitations (section 8) and model-risk rating (section 9)
- [ ] Reproduction check: stored metrics reproduced from artefacts
- [ ] Monitoring thresholds and actions (`reports/phase5/monitoring/thresholds.csv`)

## 3. Findings

| # | Finding | Severity (Low / Medium / High) | Required action | Owner | Due |
|---|---|---|---|---|---|
| 1 | | | | | |

## 4. Conditions of use

List the conditions attached to approval, for example: use limited to research;
recalibrate when cohort O/E is RED for two consecutive matured cohorts; re-validate
after any feature, target, sample or window change.

## 5. Decision

- [ ] Approved for the stated intended use, subject to the conditions above
- [ ] Approved with restrictions (state them)
- [ ] Not approved

| Role | Name | Signature | Date |
|---|---|---|---|
| Model developer | | | |
| Independent validator | | | |
| Model owner | | | |
