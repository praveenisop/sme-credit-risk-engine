# Model change log

Every change that can affect a model's outputs or the reading of its results, with
the reason. Superseded experiments are kept, not deleted. The registry
(`reports/experiments/registry.json`) records each experiment's status: champion,
challenger, sensitivity, superseded or rejected.

| Date | Change | Models affected | Reason | Evidence |
|---|---|---|---|---|
| 2026-12-14 | Phase 1 analytical dataset frozen (sample hash in manifest) | all | Reproducible inputs | `data/processed/sba_7a_modelling_sample.manifest.json`, `reports/phase1/validation_gates.json` |
| 2026-12-14 | Feature set v1 → v2: `CollateralInd` and `BusinessAge` removed | Phase 2 baselines (v1 superseded) | Era proxies with unstable default relationships | `docs/phase2_diagnosis.md`, `reports/phase2_superseded_v1/` |
| 2026-12-14 | `TermInMonths` excluded | all Stage 3 models | Outcome leakage: single-feature validation ROC-AUC above the 0.80 stop limit | `reports/phase3/leakage_screen.csv`, `reports/phase3/term_roundness_by_outcome.csv` |
| 2026-12-14 | Champion selected: `lightgbm_full`, isotonic calibration | champion | Pre-registered rule: lowest leave-one-year-out calibrated validation log loss | `reports/phase3/results.json` |
| 2026-12-14 | Bayesian hierarchical model v1 added as challenger | `bayes_hierarchical_primary` | Partial pooling across states; parameter uncertainty | `reports/phase3/bayes/summary.json` (max R-hat 1.027) |
| 2026-12-14 | Phase 5 hardening started on branch `institutional-hardening` | none (no retraining of existing models) | Internal validation, survival, Bayesian reliability, portfolio economics, monitoring | this log |
| 2026-12-14 | Bayes v2 sampling run (`bayes_hierarchical_primary_v2`) | new challenger; v1 untouched | v1 did not meet R-hat < 1.01; same model, longer sampling, target_accept 0.95 | `reports/phase5/bayes_v2/summary.json` |
| 2026-12-14 | Discrete-time competing-risks model added (`hazard_competing_risks`) | new challenger | Timing of default, repayment as a competing event, cumulative PD at several horizons | `reports/phase5/survival/summary.json` |
| 2026-12-14 | Internal validation protocol (block bootstrap, CITL, Brier skill, segment calibration, paired differences) | evaluation only; no model changed | Uncertainty and calibration evidence beyond Stage 3 | `docs/validation_report.md`, `reports/phase5/validation/` |
| 2026-12-15 | Out-of-time calibration diagnosed; **no recalibration** | champion (unchanged) | Observed rate falls after FY2009 while mean PD is flat. No matured holdout exists before the test window; re-fitting after seeing test outcomes would be test-tuning | `reports/phase5/validation/yearly.csv`, `docs/limitations.md` (items 30, 49) |
| 2026-12-15 | Refit-calibrator block bootstrap adopted for calibration-dependent intervals; naive Wilson kept only for Phase 1–2 | validation intervals (no model changed) | Fixed-calibrator intervals understate uncertainty; simulated coverage of block interval 0.92 vs Wilson 0.765 (Simulated) | `reports/phase5/validation/bootstrap_intervals.csv`, `docs/validation_report.md` |
| 2026-12-15 | Structural PSI artefact replaced: seen-level PSI for predictive features; total-variation distance for structural categoricals; `structural_mix_amber/red` = 0.10/0.20 (Assumption) | monitoring (no model changed) | Vanished training levels hit the 1e-6 PSI floor and unseen levels inflated PSI; legacy `categorical_psi` kept for the Phase 3 audit trail | `src/sme_credit/modelling/evaluation.py`, `src/sme_credit/monitoring.py`, `reports/phase5/monitoring/`, `configs/hardening.toml` |
| 2026-12-15 | Horizon reconciliation: five-year PD converted to three-year life PD (`PD_life = 1 − (1 − PD_5)^(L/5)`, L = 3.0 Assumption); break-even solved on life PD | economics (no model changed) | Carry was three years but PD was five years; expected loss and RAROC were on mixed horizons. Median validation break-even PD moves 0.59 → 0.75; approved share 86.6% → 87.3% | `reports/phase5/portfolio/`, `reports/phase4/decision_analysis.csv`, `reports/phase4_superseded_one_horizon/` (pre-change outputs) |
| 2026-12-15 | Bundled Bayesian v1 not served: `Bundle.bayes` returns None unless sidecar diagnostics pass `BAYES_RULE` (R-hat ≤ 1.01, ESS ≥ 400, no divergences) | serving only | v1 fails R-hat (1.022) and bulk ESS (201). Removal of the tracked artefact is a pending owner decision | `src/sme_credit/app_support.py`, `tests/test_bayes_serving.py`, `docs/model_artifacts.md` |
| 2026-12-15 | Validation rating: withheld share now uses eligible denominator (5.8%, limit 10% a priori); ROC-AUC intervals switched to refit scheme; PR-AUC interval removed | evaluation reports only | Withheld share had used the wrong denominator (28.0%); ROC-AUC was wrongly treated as calibration-invariant | `src/sme_credit/validation/report.py`, `configs/hardening.toml`, `docs/validation_report.md` |
| 2026-12-15 (Phase 8) | Bayesian v1 posterior removed from the application bundle (owner decision). Original kept in `models/phase3/` as research evidence; its history stays in Git | serving and bundle only; no model changed, no result changed | v1 fails the convergence rule (R-hat 1.0217, bulk ESS 200.6). Bundle builder, `Bundle.bayes`, Predict page metric and `tests/test_bayes_serving.py` updated | `src/sme_credit/app_bundle.py`, `src/sme_credit/app_support.py`, `app/views/predict.py`, `tests/test_bayes_serving.py`, `tests/test_privacy.py`, `docs/model_artifacts.md` |

## Rules

- No change to the target, sample, windows, features or champion without a new
  row here, a registry record and a re-run of the validation report.
- Promotion of a challenger needs the pre-registered selection rule (lowest
  leave-one-year-out calibrated validation log loss) **and** a paired-difference
  interval that excludes zero. Neither Phase 5 challenger is promoted.
- The FY2012–2014 test window stays exploratory: it is never used to select,
  tune or calibrate.
