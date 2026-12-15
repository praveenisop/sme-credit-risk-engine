# Tracked model artifacts: privacy, provenance and compatibility

Written for: a reviewer deciding whether the two tracked model files may stay in the public repository.

Labels: **Measured** (checked by a command, shown below), **Assumption**, **Not Available**.

## 1. What is tracked

| File | Size | SHA-256 (Measured) | Role |
|---|---|---|---|
| `app/assets/lightgbm_full.joblib` | 387,180 bytes | `e608d1eea0f9b6743644853a5d1899e42f15f024ccf4751d7d88053b7a5a21cd` | Champion PD model and isotonic calibrator, read by the Streamlit app |
Only the champion is bundled. It is copied from `models/phase3/` by `sme_credit.app_bundle`, and the copy was verified to be byte-identical to the original (matching SHA-256, Measured). The original stays in `models/`, which is git-ignored. The bundle manifest (`app/assets/manifest.json`) records the same hash.

**Research archive (not bundled, not served).** The Bayesian v1 posterior is kept as research evidence. It is removed from the application bundle, not deleted.

| Research artefact | Bytes | SHA-256 | Status |
|---|---|---|---|
| `models/phase3/bayes_hierarchical_primary.joblib` | 245,597 | `5024ff42d9b463c1f2da72fad6786fcf13cb6b6c4a581fb975413f7d3f5ee64b` | Bayesian v1 posterior and calibrator. Fails the convergence rule (max R-hat 1.0217, bulk ESS 200.6). Not bundled, not served. Local, git-ignored. Its earlier bundled copy is in published history (commit `63da31a`). |
| `models/phase3/bayes_hierarchical_primary.json` | 553 | `a28386eceecb582a0b34c76cdaf9ff25952fd02924c43bfc223178e0270bdaa6` | Sidecar with the diagnostics above. Identical to the diagnostics in `reports/phase3/bayes/summary.json` (default prior). |

The diagnostics that justify the decision remain in the repository: `reports/phase3/bayes/` and `reports/phase5/bayes_v2/`.

## 2. Privacy: no loan-level content (Measured)

Each file is a Python pickle of a dictionary with two entries, `model` and `calibrator`. Inspection found:

- **LightGBM champion:** a booster with 500 trees (num_leaves 15), the feature names, the categorical level lists (ProcessingMethod 21 levels, BorrState 62, ProjectState 61, BusinessType 4, RevolverStatus 2, FranchiseStatus 2), numeric feature ranges and the isotonic breakpoints (94). The text dump of the booster (907,317 characters) holds tree structure and those ranges only. No rows.
- **Bayesian v1:** posterior arrays of shape 400 draws × 60 state effects, 400 × 17 coefficients, band edges and level lists, and an isotonic calibrator with 59 breakpoints. No rows.
- A byte-level search for loan and borrower field names (LoanNumber, BorrName, BorrStreet, BorrCity, BorrZip, ChargeOffDate, FirstDisbursementDate, ApprovalDate, ApprovalFY) returned zero matches in both files.

The categorical levels are public SBA codes (state abbreviations, program names, business-type classes). They do not identify a person or a business.

**Limit of this check:** it is a structural and string search, not a formal proof of absence. The categories and ranges are aggregate facts about the training data; nothing in the files links a level to a count.

## 3. Provenance (Measured from sidecar files in `models/phase3/`, git-ignored)

| Field | LightGBM champion `lightgbm_full` | Bayes v1 `bayes_hierarchical_primary` |
|---|---|---|
| Training window | FY1991–2008 | FY1991–2003 |
| Training rows | 858,505 | Not stored in the sidecar |
| Calibration | isotonic (chosen by out-of-fold log loss) | isotonic |
| Sample fingerprint | `sample_sha256` 269bc664… | Not stored |
| Config fingerprint | `config_sha256` 772953f0… | Not stored |
| Convergence | not applicable | max R-hat 1.0217; min bulk ESS 200.6; **fails** the project rule (R-hat < 1.01, bulk and tail ESS ≥ 400) |
| Status | champion | challenger, not promoted |

Library versions recorded in both sidecars: lightgbm 4.7.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, Python 3.14.10.

The sample and config fingerprints refer to a local modelling sample (`data/processed/`, git-ignored) that is **not** in the repository. The fingerprints can be checked only by someone who holds that sample.

## 4. Known problems and limits

1. **Resolved in Phase 8: the non-converged Bayesian v1 posterior is no longer bundled.** The bundle builder no longer copies it, `Bundle.bayes` and the Predict page's Bayesian metric were removed, and `tests/test_bayes_serving.py` asserts that no posterior is bundled. The original is preserved as research evidence (table above). The index removal (`git rm --cached`) is part of the release commit. The converged-rule candidate is v2 (`reports/phase5/bayes_v2/`, default prior R-hat 1.0068, bulk ESS 532). v2 was not promoted. Promoting v2 would be a model decision and needs the owner's approval.
2. **Pickle format and integrity check (Measured from code).** Loading a `.joblib` file runs code in the loader. `sme_credit.modelling.artifacts.load` checks the file's SHA-256 against the `.json` sidecar stored next to it, and checks the pinned library versions, before calling `joblib.load`. The sidecar lives in the same folder as the model, so this detects corruption and mismatched copies. It does **not** protect against someone replacing both files. Anyone who can write to the repository can therefore execute code in the app. This is acceptable only for a repository whose write access is controlled.
3. **Compatibility.** The pickles reference `sme_credit.modelling` classes, so they load only with this package on the same major versions. The clean-environment test (`uv sync --locked`, then the full suite) passed on this branch.
4. **Reproducibility.** The artifacts reproduce only by rerunning the Phase 3 pipeline with the same seed, sample, config and library versions. Exact bytes may differ across library builds even with the same inputs. Not Available: a reproduction run on a second machine.
5. **Retention in public Git history.** The files are on `main` (added in commit `63da31a` on this branch's history, and present on `main`). Removing them from tracking or rewriting history would change the public record. That needs explicit owner approval; this document does not do it.

## 5. Recommendation

Keep both files for now. They contain no loan-level data (Section 2), their provenance is recorded (Section 3), and the app needs them. Two changes are recommended before a release that is presented as a product: the owner decides whether to keep the Bayes v1 artifact in the bundle or drop it in favour of a documented omission, and the owner decides whether public history stays as is.
