# Final hardening report

Written for: the project owner, deciding whether branch `institutional-hardening` can be published as a research and decision-support portfolio project.

Status: **not committed, pushed, merged or deployed.** `main` remains at `bd6bf18`.

> **Superseded in part by Phase 6.** Sections 2 (validation intervals: the row-bootstrap and fixed-calibrator intervals are superseded by the refit-calibrator scheme), 4 (Bayesian model: v1 is no longer served), 5 (portfolio economics: five-year PD now converted to a three-year life PD; figures and break-even changed), 6 (monitoring: structural PSI replaced by TVD), 8 (artefacts) and 9–11 (limitations, corrections, blockers) describe the state before Phase 6. The current record is [phase6_remediation_report.md](phase6_remediation_report.md) and [model_change_log.md](model_change_log.md). Section 1 test counts predate Phase 6 (current full suite: 373 passed, see the remediation report). Sections 3 and 7 were not changed by Phase 6.

**Readiness category:** Rigorous research and decision-support platform (tested software and empirically evaluated models). It is **not** an internally validated model, **not** independently validated, and **not** a production lending system. No IFRS 9 compliance, regulatory approval or applicability to UK or German lending is claimed.

Labels: **Measured** (produced by a run, with the file given), **Assumption**, **Illustrative**, **Simulated**, **Not Available**.

---

## 1. Software verification (Measured)

| Check | Command | Result |
|---|---|---|
| Full suite, main environment | `.venv/bin/python -m pytest -q -rs` | **361 passed, 0 failed, 0 skipped** (62.12 s) |
| Full suite, clean copy, Bayes extra | `uv sync --locked --extra bayes`, then `uv run --locked python -m pytest -q -rs` in a copy of the non-ignored files | **334 passed, 0 failed, 27 skipped** (65.58 s) |
| Skips in clean copy | `-rs` output | 1 raw-data test (no download manifest); 26 privacy tests that need a git working tree |
| Ruff lint | `ruff check .` | All checks passed |
| Ruff format | `ruff format --check .` | 143 files already formatted |
| Lockfile | `uv lock --check` | Resolved 72 packages; consistent |
| Requirements | `uv export --locked ...` vs `requirements.txt` | match |
| Whitespace | `git diff --check` | clean (exit 0) |
| Validation reproduction | `uv run --locked python -m sme_credit.validation.run` | exit 0; 72 stored metrics reproduced exactly |
| App bundle | `uv run --locked python -m sme_credit.app_bundle` | 65 files; champion `lightgbm_full`; privacy gate passed |
| App pages | `tests/test_app.py` (14 pages, parametrised) | all pass (automated AppTest only; **no browser testing**) |

Bayesian tests (`test_bayes.py`, `test_bayes_reliability.py`) ran in both environments and passed (10 tests). They are not skipped when PyMC is installed.

## 2. Validation run (Measured)

Final run: `validation5.log` (exit 0). Earlier attempt `validation4.log` failed only at report generation (`IntCastingNaNError` on a `blocks` column of the refit rows). That was fixed in `stats.py` and the run repeated. No experiment result changed between the two runs; the logs are kept in the scratchpad.

Champion `lightgbm_full`, validation FY2009–11 (out-of-fold calibrated, decides), test FY2012–14 (exploratory), stress FY2015–16 (informational). Intervals: 95% approval-month block bootstrap, 500 replicates, calibrator refit in every replicate; model not refitted.

| window | ROC-AUC [95%] | log loss [95%] | CITL, slope fixed 1 [95%] | calibration slope [95%] | mean PD vs observed |
|---|---|---|---|---|---|
| Validation | 0.6764 [0.6576, 0.6886] | 0.2097 [0.2001, 0.2206] | +0.00 [−0.02, +0.02] | 0.86 [0.77, 0.90] | 5.76% vs 5.78% |
| Test | 0.6073 [0.5950, 0.6196] | 0.1538 [0.1504, 0.1572] | −0.33 [−0.40, −0.26] | 0.64 [0.56, 0.70] | 4.84% vs 3.55% |
| Stress | 0.6070 [0.5956, 0.6166] | 0.1743 [0.1708, 0.1784] | −0.15 [−0.22, −0.08] | 0.64 [0.55, 0.69] | 4.88% vs 4.24% |

**Interpretation.** Discrimination out of time is modest (AUC about 0.61). Calibration does not transfer: predictions are too high out of time (mean PD above observed, negative CITL, slope well below 1). Validation calibration is good by construction, since the calibrator is fitted there. Out-of-time miscalibration is the main weakness of this model.

Measured in `reports/phase5/validation/`: one `model_risk.json` rating. Overall **HIGH**, driven by *Discrimination* (test lower bound 0.595, below the 0.60 medium threshold) and *Stability* (population drift). *Data and target*: **MEDIUM**, with 5.8% of eligible loans outcome-withheld (limit 10%, set a priori) and 23.3% of PIF rows on batch dates (affects survival only).

Simulated check of the interval method (**Simulated**: 60 approval months, shared monthly logit shock sd 0.5; 200 datasets): block-bootstrap 95% interval coverage of the marginal rate 0.92; naive Wilson 0.765. The block method slightly undercovers with 60 clusters.

## 3. Survival analysis (Measured, `reports/phase5/survival/summary.json`)

- Discrete-time competing-risks model (charge-off vs paid-in-full), multinomial logit on loan-year rows; converged in 81 iterations; runtime 458.2 s.
- Five-year calibrated metrics: validation ROC-AUC 0.6317, test 0.5566, stress 0.5514. Test calibration intercept −1.70, slope 0.54.
- Paid-in-full dates are unreliable (batch dates); repayment hazards are reported but not interpreted. The survival model is a challenger and is not better than the champion out of time.

## 4. Bayesian model (Measured, `reports/phase5/bayes_v2/summary.json`, `reports/phase3/bayes/summary.json`)

| Model | max R-hat | min bulk ESS | divergences | min BFMI | converged by project rule |
|---|---|---|---|---|---|
| v2 default prior | 1.0068 | 532 | 0 | 0.75 | yes |
| v2 wide prior | 1.0066 | 568 | 0 | 0.75 | yes |
| v2 tight prior | 1.0090 | 396 | 0 | 0.72 | **no** (bulk ESS < 400) |
| v1 (served in the app bundle) | 1.0217 | 200.6 | 0 | — | **no** |

v2 is not promoted. The bundle serves v1, which fails the rule; the predict page now labels its interval as not converged, and the PD does not use it.

## 5. Portfolio economics (Measured with Assumptions, `reports/phase5/portfolio/`)

- Severity proxy (LGD slot): 0.626 = charge-off ÷ approved amount, amount-weighted, defaulted loans, FY1991–2003. It is conditional on default, gross of the guarantee and gross of recoveries. It is **not economic LGD**. It is one constant for all loans. It exceeds 1 for 2.7% of development defaults (cause NOT VERIFIED).
- CCF 1.0 and guarantee honoured 1.0 are Assumptions.
- Validation: gross EL rate 0.01867, lender EL rate 0.00452; test 0.01721 / 0.00511.
- EL rates are **exposure-weighted** (Σ EL ÷ Σ EAD). They are not comparable with the count-weighted mean PD (5.76%). Amount-weighting gives an implied PD of about 2.98%.
- Realised comparison (proxy: charge-off amount ÷ EAD): validation 0.01807 against EL 0.01867; **test 0.01181 against EL 0.01721**. Out of time, expected loss overstates realised loss, consistent with the over-prediction above.
- RAROC: the income term spreads over an assumed three-year expected life while EL uses the five-year PD; the figure is labelled annualised but the numerator is not annualised. Treat RAROC as illustrative until the horizon is reconciled.

## 6. Monitoring (Measured, `reports/phase5/monitoring/`)

- Structural (categorical) PSI for `ProcessingMethod` is 3.7–8.4. Analysis of the PSI code (`sme_credit.modelling.evaluation.psi`): a category absent from the reference gets a share floor of 1e-6. With its current share of about 7.85%, that single category contributes about 0.885 to PSI. Structural values are therefore largely an artefact of the floor, not a calibrated measure of drift. Reported separately from predictive alerts; not used to judge the model.
- Predictive alerts use O/E, AUC drop and predictive feature PSI with stated thresholds.

## 7. Authorship and attribution (verified, `git log`, GitHub API)

- All 7 commits on this history (`abb2aed` to `bd6bf18`) have author and committer `Praveen Bastia <113718615+praveenisop@users.noreply.github.com>`. No personal address appears in history.
- All 7 commit messages carry a `Co-Authored-By: Claude …<noreply@anthropic.com>` trailer (4 Opus 5.5, 3 Haiku 5.5). The assistant added these trailers while following earlier attribution instructions. They were not requested by the owner and conflict with the owner's stated position.
- GitHub contributors API (`repos/praveenisop/sme-credit-risk-engine/contributors`): one contributor, `praveenisop`, 7 contributions. Claude does **not** appear as a contributor. It appears on the commit pages as a co-author because GitHub renders `Co-authored-by` trailers.
- `origin/main` is `bd6bf18`, so the trailers are already published.
- **Local change made:** `.git/hooks/commit-msg` (untracked, not in the repository) removes `Co-Authored-By` lines naming Claude or Anthropic from future commits. Tested in a throwaway repository. Reversible by deleting the file.
- **Not done (needs your approval):** rewriting `main` to remove the trailers. That changes all seven commit hashes and requires a force-push, which affects anyone who has cloned or forked. Options: (a) leave history and state the AI assistance in the README; (b) rewrite and force-push; (c) keep the trailers as an honest disclosure.

## 8. Artifacts (Measured, `docs/model_artifacts.md`)

- Both tracked files are byte-identical to `models/phase3/` (SHA-256 verified).
- No loan-level content: string search for loan and borrower field names found nothing; the LightGBM model holds trees, category lists and feature ranges only; the Bayes file holds posterior arrays of 400 draws over 60 states.
- Integrity check uses a sidecar in the same folder: detects corruption, not replacement of both files. Loading a pickle runs code. Acceptable only with controlled write access to the repository.
- The bundled Bayes artifact is v1 (see section 4).

## 9. Limitations that remain

See `docs/limitations.md` items 1–48. Items added or corrected in this round: 31 (severity proxy: conditional on default, severity above 1 for 2.7%), 36 (what the intervals cover), 39 (rating rule and evidence), 44 (model-estimation uncertainty not quantified), 45 (block-bootstrap undercoverage with few clusters, simulated), 46 (Phase 1–2 Wilson intervals naive), 47 (served Bayes v1 not converged), 48 (tracked artifacts).

Additional weaknesses found in this review, not yet listed as items: EL and realised loss over-predict out of time (section 5); the structural PSI floor (section 6); the RAROC horizon mismatch (section 5); constant LGD across loans.

## 10. Corrections made in this round

- M1: calibration-dependent intervals now re-estimate the calibrator (refit scheme); fixed-calibrator intervals kept as sensitivity.
- M2: rate intervals (reliability, segments, years) use approval-month blocks; Wilson kept as naive.
- M5: Data-and-target rating shows measured withheld and PIF-batch shares; withheld limit 10% is a stated a-priori assumption.
- L2: 5 new statistical-property tests (slope recovery, simulated coverage, pooled width, refit width, reliability width).
- L3: severity-proxy wording in config, methodology, status and limitations.
- Found during review and fixed: a wrong denominator in the withheld share (28%, corrected to 5.8%); a wrong claim that AUC is invariant to calibration (refit used for validation AUC); a model-card column labelled "cal. intercept" that was a free-slope intercept, not CITL; PR-AUC intervals that the refit scheme does not cover (removed from the report and app); a Bayes interval on the predict page presented without the convergence warning; a rounded 0.93 quoted for the leakage AUC (exact 0.927).

## 11. Remaining blockers and actions (priority order)

1. Decide the history question (section 7). Nothing else publishable depends on it.
2. Decide whether to keep the Bayes v1 artifact in the bundle, or drop it, or promote v2 (requires a model decision).
3. Address out-of-time calibration: recalibrate on recent matured cohorts, or document the model as unsuitable for current-period PD.
4. Reconcile RAROC horizon; fix or label the structural PSI floor (apply a documented smoothing rule, then rerun monitoring).
5. Browser-level check of the Streamlit app (not performed; only automated AppTest).
6. Clean up remaining Phase 1–2 naive intervals in generated reports.

## 12. Reproduction commands

```
uv sync --locked
uv sync --locked --extra bayes
.venv/bin/python -m pytest -q -rs
uv run --locked ruff check .
uv run --locked ruff format --check .
uv lock --check
uv run --locked python -m sme_credit.validation.run
uv run --locked python -m sme_credit.app_bundle
```

Raw data must be downloaded locally before the experiment commands will run. It is not in the repository.
