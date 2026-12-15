# Phase 6 technical remediation report

Status: **not committed, staged, pushed, merged or deployed.** `main` remains at `bd6bf18`. Nothing in Git history has been rewritten. Every release action is listed as pending in section 7 and needs your explicit approval.

Labels: **Measured** (produced by a run, command given), **Assumption** (stated modelling or business choice), **Illustrative**, **Simulated** (generated data, process described), **Not Available**.

---

## 1. Summary of findings and decisions

| # | Objective | Finding (Measured unless stated) | Decision and status |
|---|---|---|---|
| 1 | Out-of-time calibration | Mean PD is flat at 4.8–6.4% across FY2009–16 while the observed rate falls from 8.81% (2009) to 3.35–3.83% (2011–14). O/E is 1.76 in 2009, 0.66 in 2011, and 0.70–0.78 in the test window. | **No recalibration.** No matured out-of-sample cohort exists before the test window. Re-fitting after seeing test outcomes would be test-tuning. Documented as a limitation (`docs/limitations.md` items 30, 49). |
| 2 | Structural PSI artefact | The legacy PSI of `ProcessingMethod` (2–8) was an artefact of vanished training levels hitting the 1e-6 floor. Unseen-level share is 0.03% in 2009, so it is not the main cause. Vanished training mass is 14.5% in 2009. | **Fixed.** Predictive features use seen-level PSI. Structural features use total-variation distance (TVD). The shift is genuine (TVD 0.24–0.35), not an artefact. Structural state is RED in every cohort, reported separately from the overall state. |
| 3 | Bayesian convergence | v1 (bundled): max R-hat 1.0217, bulk ESS 201. v2 default prior: R-hat 1.0068, bulk ESS 532, passes. v2 wide prior: passes (bulk ESS 568). v2 tight prior: R-hat 1.0090, **bulk ESS 396, fails**. | **Not promoted.** Promotion also needs a paired log-loss difference that excludes zero (not met). |
| 4 | Horizon reconciliation | The PD is five-year cumulative, but the carry was assumed over three years. Expected loss and RAROC mixed horizons. | **Fixed.** Five-year PD converted to life PD with `PD_life = 1 − (1 − PD_5)^(L/5)`, L = 3.0 (Assumption). Median validation break-even PD moves 0.59 → 0.75 (five-year scale). Approved share moves 86.6% → 87.3%. Five-year cumulative and annual figures are labelled separately. |
| 5 | Documentation reconciliation | Several documents still described structural PSI, v1 as served, the all-priors convergence claim, and the pre-change break-even. | **Updated:** README, PROJECT_STATUS, model card, methodology, demo walkthrough, model artefacts, limitations, change log. `docs/final_hardening_report.md` carries a supersession banner (its sections 4–6 and 9–11 are superseded). |
| 6 | Bayesian artefact | The bundled v1 posterior fails the convergence rule. | **Not served.** `Bundle.bayes` returns None unless sidecar diagnostics pass `BAYES_RULE`; the predict page shows "Not Available". **Removal from the bundle is a pending owner decision** (section 7). |
| 7 | Regression tests | Each corrected defect has a test (section 4). | Full suite passes (section 3). |

---

## 2. Exact file changes

All changes are uncommitted working-tree edits on `institutional-hardening`.

**Code (`src/sme_credit/`)**

- `modelling/evaluation.py`: added `categorical_psi_seen` (PSI over seen levels; reports `unseen_share`) and `categorical_tvd`. The legacy `categorical_psi` is unchanged, for the Phase 3 audit trail. Its docstring notes the floor artefact.
- `monitoring.py`: categorical PSI uses `categorical_psi_seen`; `tvd_<feature>` columns; `structural_mix_change` replaces the retired `structural_psi`; `structural_state` uses `structural_mix_amber/red`; threshold table and rationale updated.
- `risk/engine.py`: `Economics.pd_horizon_years` (5.0); `loan_life_pd`, `horizon_pd_from_life`; `expected_profit` uses life PD and reports `pd_horizon, pd_life, exposure_years, net_carry, expected_loss_life, expected_profit`; `breakeven_pd` solves on life PD and returns the five-year-scale PD.
- `risk/portfolio.py`: RAROC uses `engine.loan_life_pd`.
- `risk/portfolio_run.py`: `el_rate_lender_annual_avg`, `el_rate_gross_annual_avg`; `summary.json` gains `horizon_conventions`.
- `app_support.py`: `BAYES_RULE`, `bayes_meets_rule`; `Bundle.bayes` gated.
- `validation/report.py`: withheld share uses the eligible denominator; ROC-AUC shows refit-scheme intervals only; PR-AUC interval removed; width-table text corrected.

**Configuration**

- `configs/hardening.toml`: `[monitoring] structural_mix_amber = 0.10`, `structural_mix_red = 0.20` (Assumptions set before reviewing remediated results); `[model_risk] withheld_share_high = 0.10` (a priori, Assumption).
- `configs/risk.toml`: `[economics] pd_horizon_years = 5.0`; `expected_life_years = 3.0` retained (Assumption); comments updated.

**App**

- `app/views/predict.py`: "Not Available" when the Bayesian model is not served.
- `app/views/governance.py`: `structural_mix_change` column.
- `app/views/stress.py`: label "Five-year cumulative EL ÷ EAD".
- `app/views/el_calculator.py`: break-even explanation on the life-PD basis.
- `app/views/overview.py`: TermInMonths AUC 0.93 → 0.927 (source `reports/phase3/leakage_screen.csv`).

**Tests**

- `tests/test_modelling.py`: four PSI/TVD regression tests.
- `tests/test_monitoring.py`: updated; `test_structural_state_uses_the_worse_of_mix_change_and_unseen_share`; `test_structural_feature_mix_change_is_still_reported`.
- `tests/test_risk.py`: four horizon tests.
- `tests/test_bayes_serving.py` (new): four serving-gate tests.
- `tests/test_validation_stats.py`: five statistical-property tests.
- `tests/test_validation_report.py`: withheld-rating tests; `zip(strict=True)`.

**Documentation:** `README.md`, `docs/PROJECT_STATUS.md`, `docs/model_card.md`, `docs/methodology.md`, `docs/demo_walkthrough.md`, `docs/model_artifacts.md`, `docs/limitations.md` (items 30, 41, 47, 48, new 49–52), `docs/model_change_log.md` (seven Phase 6 rows), `docs/validation_report.md` (regenerated), `docs/final_hardening_report.md` (supersession banner), `docs/phase6_remediation_report.md` (this file).

**Generated outputs (re-run)**

- `reports/phase5/validation/` (validation run 5, exit 0; reproduction 72/72 matched).
- `reports/phase5/monitoring/`.
- `reports/phase5/portfolio/`.
- `reports/phase4/decision_analysis.csv` and the other Phase 4 outputs were re-run. Pre-change outputs were **preserved** in `reports/phase4_superseded_one_horizon/` (7 files). Only `decision_analysis.csv` changed in value.
- `app/assets/` bundle rebuilt (65 files; champion `lightgbm_full`).

Backups before re-runs: `scratchpad/before/monitoring`, `scratchpad/before/portfolio`, `scratchpad/val_before/`. These are local scratch copies only.

---

## 3. Commands and test results (Measured)

| Check | Command | Result |
|---|---|---|
| Validation run | `uv run --locked python -m sme_credit.validation.run` (log `scratchpad/validation5.log`) | exit 0; reproduction 72/72 matched |
| Monitoring | `uv run --locked python -m sme_credit.monitoring` | exit 0 |
| Portfolio | `uv run --locked python -m sme_credit.risk.portfolio_run` | exit 0 |
| Phase 4 risk | `uv run --locked python -m sme_credit.risk.run` | exit 0 |
| Bundle | `uv run --locked python -m sme_credit.app_bundle` | "bundled 65 files; champion lightgbm_full" |
| Full suite | `uv run --locked pytest -q` | **373 passed**, 0 failed, 0 skipped, 63.99 s |
| Lint | `uv run --locked ruff check .` | All checks passed |
| Format | `uv run --locked ruff format --check .` | 144 files already formatted |
| Whitespace | `git diff --check` | no output (clean) |
| Lock | `uv lock --check` | resolved, consistent |
| Requirements | `uv export --locked --no-dev` vs `requirements.txt` | identical apart from the header comment |
| Clean-copy reproduction | copy of non-ignored files (`git ls-files -co --exclude-standard`), `uv sync --locked --extra bayes`, `pytest -q` | **346 passed, 27 skipped**, 75.53 s |

The 27 skips in the clean copy are tests that need the gitignored raw data (`data/raw/`, `data/processed/`). They are skipped, not failed, which matches the earlier clean-copy run.

---

## 4. Regression tests for corrected defects

| Defect | Test(s) |
|---|---|
| A new category inflates PSI over seen levels | `tests/test_modelling.py::test_new_category_does_not_inflate_seen_level_psi` (toy: legacy PSI 1.4625 vs seen-level 0.0067, Illustrative) |
| Seen-level PSI still detects a real shift | `test_seen_level_psi_still_detects_a_genuine_shift_in_seen_levels` |
| TVD counts vanished and new levels | `test_total_variation_counts_vanished_and_new_levels` |
| Identical mix gives zero PSI | `test_seen_level_psi_is_zero_for_identical_mix` |
| Structural state uses the worse of TVD and unseen share; structural change does not set overall state | `tests/test_monitoring.py::test_structural_state_uses_the_worse_of_mix_change_and_unseen_share` |
| Structural TVD still reported; `structural_psi` removed | `test_structural_feature_mix_change_is_still_reported` |
| Life-PD conversion is identity at the horizon and closed form otherwise | `tests/test_risk.py::test_loan_life_pd_is_identity_at_the_horizon_and_closed_form_otherwise` |
| Horizon PD round trip | `test_horizon_pd_round_trip` |
| Expected loss covers the same years as the carry | `test_expected_loss_covers_the_same_years_as_the_carry` |
| Break-even is on the five-year scale and gives zero profit | `test_breakeven_pd_is_on_the_five_year_scale_and_gives_zero_profit` |
| Non-converged Bayesian posterior is not served | `tests/test_bayes_serving.py` (v1 rejected; v2 default accepted; tight rejected; missing or partial diagnostics rejected; the real bundle returns `bayes is None`) |
| Block bootstrap intervals are wider than naive and cover (Simulated) | `tests/test_validation_stats.py` (five tests, including coverage ≥ 0.88 and Wilson below block − 0.05) |
| Withheld-share rating uses the eligible denominator | `tests/test_validation_report.py` (withheld HIGH; missing withheld → NOT RATED) |

---

## 5. Updated metrics (Measured unless labelled)

**Champion `lightgbm_full` (refit-calibrator 95% intervals, approval-month blocks, 500 replicates)**

| Window | n | observed | mean PD | ROC-AUC | log loss | CITL (slope fixed 1) | slope |
|---|---|---|---|---|---|---|---|
| Validation FY2009–11 (decides) | 120,000 | 5.78% | 5.76% | 0.6764 [0.6576, 0.6886] | 0.2097 [0.2001, 0.2206] | +0.00 [−0.02, +0.02] | 0.86 [0.77, 0.90] |
| Test FY2012–14 (exploratory) | 120,460 | 3.55% | 4.84% | 0.6073 [0.5950, 0.6196] | 0.1538 [0.1504, 0.1572] | −0.33 [−0.40, −0.26] | 0.64 [0.56, 0.70] |
| Stress FY2015–16 (informational) | 104,397 | 4.24% | 4.88% | 0.6070 [0.5956, 0.6166] | 0.1743 [0.1708, 0.1784] | −0.15 [−0.22, −0.08] | 0.64 [0.55, 0.69] |

Note: the earlier "cal. intercept" column was a free-slope intercept, not CITL. The earlier row-bootstrap intervals are superseded.

**Structural TVD (`ProcessingMethod`, Measured):** 2009 0.2603; 2010 0.2358; 2011 0.2438; 2012 0.2920; 2013 0.3098; 2014 0.3351; 2015 0.3453; 2016 0.3462. Structural state RED in all cohorts. Overall states: 2009 RED, 2010 AMBER, 2011 RED, 2012–2016 RED.

**Bayesian (Measured)**

| Run | prior | max R-hat | min bulk ESS | min tail ESS | divergences | min BFMI | rule met |
|---|---|---|---|---|---|---|---|
| v1 (bundled) | default | 1.0217 | 201 | 347 | 0 | — | no |
| v2 | default | 1.0068 | 532 | 771 | 0 | 0.75 | yes |
| v2 | tight | 1.0090 | 396 | 697 | 0 | 0.72 | no |
| v2 | wide | 1.0066 | 568 | 941 | 0 | 0.75 | yes |

**Economics (Measured, with Assumptions):** gross EL rate (five-year cumulative, exposure-weighted) 1.87% / 1.72% / 1.73% (validation / test / stress); lender-retained 0.45% / 0.51% / 0.51%; annual average lender 0.090% / 0.102% / 0.102%. RAROC median 0.619 / 0.646 / 0.636, under the flat 8% capital ratio and 6% margin (Assumptions; not findings). Median validation break-even PD 0.59 → 0.75 after reconciliation.

**Survival (unchanged, Measured):** five-year calibrated validation ROC-AUC 0.6317; test 0.5566; stress 0.5514.

**Simulated coverage check:** 200 datasets, 60 approval months, shared logit shock sd 0.5. Block bootstrap 95% coverage 0.92. Naive Wilson 0.765. Mean width block 0.0287, Wilson 0.0188.

---

## 6. Remaining limitations

These are carried in `docs/limitations.md` (items 30, 41, 44–52).

1. **Out-of-time miscalibration is not corrected.** The champion over-predicts the later cohorts. No recalibration was made, and none can be validated without a matured holdout.
2. **The L = 5 economics sensitivity has not been run.** The horizon assumption (L = 3.0) drives the break-even and RAROC changes. Running it needs a copy of the Phase 4 pipeline with `expected_life_years = 5.0`, which is outside this round. Until it is run, no sensitivity figure is reported.
3. **Bayesian: no model passes every rule under all priors.** The tight v2 prior fails the bulk-ESS rule. The bundled v1 is not served but remains in the bundle.
4. **Interval scope.** The refit intervals re-estimate the calibrator but not the LightGBM model. Block bootstrap undercovers with few clusters (0.92 Simulated). The uncertainty of the fitted model itself is not quantified.
5. **Monitoring thresholds** (TVD 0.10 / 0.20, unseen share) are Assumptions set before reviewing the remediated results.
6. **RAROC and EL** depend on the flat 8% capital ratio, the 6% margin, CCF 1.0 and the measured severity proxy (not economic LGD). They are not evidence of SBA lending profitability.
7. **App review** was done with the Streamlit test harness (AppTest), not in a browser.
8. **Authorship.** Seven commits on `institutional-hardening` and `main` carry `Co-Authored-By: Claude` trailers. Rewriting history would change all commit hashes and need a force-push.
9. **No external validation.** Sign-off is an unfilled template.

---

## 7. Pending owner decisions (no release action taken)

1. **Resolved in Phase 8 (owner decision, 2026-12-15): the bundled Bayesian v1 artefact is removed from the application bundle; the original is kept as research evidence** (see `docs/model_artifacts.md`). The text below is the Phase 6 record.
   Original item: This needs `git rm --cached` (a staging action) and a change to `tests/test_privacy.py`, which currently requires every tracked `.joblib` to be in the manifest. Not done: staging is prohibited without approval.
2. **Run the L = 5 economics sensitivity** and decide whether the three-year life stays the configured Assumption.
3. **Rewrite history to remove the Claude co-author trailers** (force-push to `origin/main`). Not done. A local, untracked `commit-msg` hook strips the trailers for future commits only; it is in `.git/hooks/` and is not versioned.
4. **Keep or delete `reports/phase4_superseded_one_horizon/`.** It is kept now as the audit trail.
5. **Commit and publish.** Nothing has been staged, committed, pushed, merged or deployed.

---

## 8. Reproduction

```bash
uv sync --locked --extra bayes
uv run --locked python -m sme_credit.validation.run
uv run --locked python -m sme_credit.monitoring
uv run --locked python -m sme_credit.risk.portfolio_run
uv run --locked python -m sme_credit.risk.run
uv run --locked python -m sme_credit.app_bundle
uv run --locked pytest -q
uv run --locked ruff check . && uv run --locked ruff format --check .
```

The Bayesian refit (`python -m sme_credit.modelling.bayes`) was not repeated in this round. Its outputs are the Phase 3 and Phase 5 results cited above.
