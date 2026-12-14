"""Phase 2 baseline tests. SYNTHETIC data only. Fast: small grids and small samples."""

import shutil
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_credit.baseline.features import FeatureSchema, prepare_frame
from sme_credit.baseline.metrics import (
    brier,
    calibration_intercept_slope,
    cohort_bootstrap,
    confusion_at,
    logloss,
    pr_auc,
    reliability_table,
    roc_auc,
    row_bootstrap,
    youden_threshold,
)
from sme_credit.baseline.model import (
    ModelSpec,
    build_pipeline,
    fit_pipeline,
    load_artifact,
    predict_proba,
    save_artifact,
    unseen_category_counts,
)
from sme_credit.baseline.train import run as train_run

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = FeatureSchema(
    numeric=("GrossApproval", "SBAGuaranteedApproval", "TermInMonths"),
    log_numeric=("GrossApproval", "SBAGuaranteedApproval"),
    categorical=("RevolverStatus", "ProcessingMethod", "BorrState", "FranchiseStatus"),
)
PRIMARY_NOT_ALLOWED = {
    "NaicsSector",
    "InitialInterestRate",
    "FixedorVariableInterestInd",
    "FranchiseCode",
}


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    amount = rng.lognormal(11, 1, size=n)
    revolver = rng.choice(["0", "1"], size=n)
    method = rng.choice(["PN", "PP", "CX"], size=n, p=[0.6, 0.3, 0.1])
    state = rng.choice(["CA", "NY", "TX"], size=n)
    franchise = rng.choice(["coded", "unknown"], size=n)
    logit = -2.5 + 0.4 * (np.log(amount) - 11) + 0.5 * (franchise == "unknown")
    y = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    return pd.DataFrame(
        {
            "source_file": "synthetic.csv",
            "source_row": np.arange(n),
            "GrossApproval": amount,
            "SBAGuaranteedApproval": amount * 0.5,
            "TermInMonths": rng.choice([60.0, 84.0, 120.0], size=n),
            "RevolverStatus": revolver,
            "ProcessingMethod": method,
            "BorrState": state,
            "FranchiseStatus": franchise,
            "y": y,
        }
    )


@pytest.fixture(scope="module")
def fitted():
    df = _frame(4000, seed=1)
    pipe = build_pipeline(
        SCHEMA, ModelSpec(alpha=1.0, class_weight="none"), seed=42, max_iter=500
    )
    fit_pipeline(pipe, SCHEMA, df, df["y"].to_numpy())
    return pipe, df


# ---- configuration and leakage guard ---------------------------------------------


def test_baseline_config_excludes_naics_and_interest_fields():
    cfg = tomllib.loads(
        (ROOT / "configs" / "baseline.toml").read_text(encoding="utf-8")
    )
    used = set(cfg["features"]["numeric"]) | set(cfg["features"]["categorical"])
    assert not (used & PRIMARY_NOT_ALLOWED)


def test_v2_config_excludes_era_coded_features():
    # Removed after the out-of-time diagnosis (reports/phase2_diagnosis).
    cfg = tomllib.loads(
        (ROOT / "configs" / "baseline.toml").read_text(encoding="utf-8")
    )
    used = set(cfg["features"]["numeric"]) | set(cfg["features"]["categorical"])
    assert not (used & {"CollateralInd", "BusinessAge"})


def test_baseline_config_uses_no_forbidden_fields():
    from sme_credit.dataset import FORBIDDEN_IN_SAMPLE

    cfg = tomllib.loads(
        (ROOT / "configs" / "baseline.toml").read_text(encoding="utf-8")
    )
    used = set(cfg["features"]["numeric"]) | set(cfg["features"]["categorical"])
    assert not (used & FORBIDDEN_IN_SAMPLE)


def test_schema_rejects_forbidden_fields():
    with pytest.raises(ValueError, match="forbidden"):
        FeatureSchema(
            numeric=("GrossApproval",), log_numeric=(), categorical=("LoanStatus",)
        )


def test_schema_rejects_log_field_not_numeric():
    with pytest.raises(ValueError, match="subset"):
        FeatureSchema(
            numeric=("TermInMonths",), log_numeric=("GrossApproval",), categorical=()
        )


# ---- input cleaning ---------------------------------------------------------------


def test_missing_feature_column_raises():
    df = _frame(10, seed=2).drop(columns=["BorrState"])
    with pytest.raises(ValueError, match="missing feature columns"):
        prepare_frame(df, SCHEMA)


def test_negative_amount_is_rejected_for_log_features():
    df = _frame(10, seed=2)
    df.loc[0, "GrossApproval"] = -5.0
    with pytest.raises(ValueError, match="negative amount"):
        prepare_frame(df, SCHEMA)


def test_infinite_amount_is_rejected():
    df = _frame(10, seed=2)
    df.loc[0, "TermInMonths"] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        prepare_frame(df, SCHEMA)


def test_blank_categorical_becomes_missing_and_is_imputed_to_unknown():
    df = _frame(20, seed=3)
    df["ProcessingMethod"] = ""
    cleaned = prepare_frame(df, SCHEMA)
    assert cleaned["ProcessingMethod"].isna().all()


# ---- missing values and unseen categories at inference ---------------------------


def test_missing_numeric_values_are_imputed_and_predictions_are_finite(fitted):
    pipe, df = fitted
    probe = df.head(50).copy()
    probe.loc[:, "GrossApproval"] = np.nan
    probe.loc[:, "TermInMonths"] = np.nan
    p = predict_proba(pipe, SCHEMA, probe)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_unseen_category_is_encoded_as_reference_level(fitted):
    pipe, df = fitted
    base = df.head(30).copy()
    base["ProcessingMethod"] = "PN"
    reference = pipe.named_steps["preprocess"].named_transformers_["categorical"]
    levels = reference.named_steps["onehot"].categories_[0]
    ref_level = levels[0]  # dropped level: all zeros
    as_reference = base.copy()
    as_reference["ProcessingMethod"] = ref_level
    unseen = base.copy()
    unseen["ProcessingMethod"] = "NEVER_SEEN_CODE"
    np.testing.assert_allclose(
        predict_proba(pipe, SCHEMA, as_reference),
        predict_proba(pipe, SCHEMA, unseen),
        rtol=0,
        atol=1e-12,
    )


def test_unseen_categories_are_counted(fitted):
    pipe, df = fitted
    probe = df.head(40).copy()
    probe.iloc[:7, probe.columns.get_loc("ProcessingMethod")] = "NEW"
    counts = unseen_category_counts(pipe, SCHEMA, probe)
    assert counts["ProcessingMethod"] == 7
    assert counts["BorrState"] == 0


def test_inference_ignores_extra_columns_and_never_uses_outcome(fitted):
    pipe, df = fitted
    base = predict_proba(pipe, SCHEMA, df.head(100))
    leaky = df.head(100).copy()
    leaky["LoanStatus"] = "CHGOFF"  # would leak if used; must be ignored
    np.testing.assert_array_equal(base, predict_proba(pipe, SCHEMA, leaky))


def test_inference_does_not_change_the_fitted_model(fitted):
    pipe, df = fitted
    coef_before = pipe.named_steps["model"].coef_.copy()
    predict_proba(pipe, SCHEMA, df.head(200))
    np.testing.assert_array_equal(coef_before, pipe.named_steps["model"].coef_)


# ---- reproducibility and artifacts -------------------------------------------------


def test_training_is_reproducible():
    df = _frame(2000, seed=4)
    spec = ModelSpec(alpha=1.0, class_weight="none")
    a = fit_pipeline(
        build_pipeline(SCHEMA, spec, seed=42, max_iter=500),
        SCHEMA,
        df,
        df["y"].to_numpy(),
    )
    b = fit_pipeline(
        build_pipeline(SCHEMA, spec, seed=42, max_iter=500),
        SCHEMA,
        df,
        df["y"].to_numpy(),
    )
    np.testing.assert_array_equal(
        a.named_steps["model"].coef_, b.named_steps["model"].coef_
    )


def test_saved_artifact_gives_identical_predictions(fitted, tmp_path):
    pipe, df = fitted
    path = tmp_path / "m.joblib"
    save_artifact(pipe, SCHEMA, path, {"experiment": "test"})
    loaded, schema, meta = load_artifact(path)
    assert schema == SCHEMA
    assert meta["artifact_sha256"]
    np.testing.assert_array_equal(
        predict_proba(pipe, SCHEMA, df.head(300)),
        predict_proba(loaded, schema, df.head(300)),
    )


def test_tampered_artifact_is_refused(fitted, tmp_path):
    pipe, _ = fitted
    path = tmp_path / "m.joblib"
    save_artifact(pipe, SCHEMA, path, {"experiment": "test"})
    with path.open("ab") as fh:
        fh.write(b"tampered")
    with pytest.raises(RuntimeError, match="SHA-256"):
        load_artifact(path)


# ---- metrics ----------------------------------------------------------------------


def test_discrimination_metrics_on_known_cases():
    y = np.array([0, 0, 1, 1])
    p_perfect = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc(y, p_perfect) == 1.0
    assert pr_auc(y, p_perfect) == 1.0


def test_log_loss_and_brier_on_known_values():
    y = np.array([0, 1])
    p = np.array([0.5, 0.5])
    assert logloss(y, p) == pytest.approx(np.log(2))
    assert brier(y, p) == pytest.approx(0.25)


def test_calibration_recovers_perfect_calibration():
    rng = np.random.default_rng(7)
    p = rng.uniform(0.02, 0.6, size=60_000)
    y = (rng.uniform(size=p.size) < p).astype(int)
    intercept, slope = calibration_intercept_slope(y, p)
    assert abs(intercept) < 0.05
    assert abs(slope - 1.0) < 0.05


def test_calibration_detects_overprediction():
    rng = np.random.default_rng(8)
    p_true = rng.uniform(0.02, 0.4, size=60_000)
    y = (rng.uniform(size=p_true.size) < p_true).astype(int)
    p_too_high = np.clip(p_true * 2, 0, 0.99)
    intercept, _ = calibration_intercept_slope(y, p_too_high)
    assert intercept < -0.3  # predictions too high on average


def test_youden_threshold_separates_perfectly_separable_classes():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.6, 0.7, 0.9])
    result = youden_threshold(y, p)
    assert result["youden_j"] == pytest.approx(1.0)
    assert 0.3 < result["threshold"] <= 0.6


def test_confusion_matrix_and_rates():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2, 0.8])
    c = confusion_at(y, p, threshold=0.5)
    assert (c["tp"], c["fp"], c["tn"], c["fn"]) == (2, 1, 2, 1)
    assert c["precision"] == pytest.approx(2 / 3)
    assert c["recall"] == pytest.approx(2 / 3)
    assert c["specificity"] == pytest.approx(2 / 3)


def test_reliability_table_covers_every_row():
    rng = np.random.default_rng(9)
    p = rng.uniform(size=1000)
    y = (rng.uniform(size=1000) < p).astype(int)
    rel = reliability_table(y, p, bins=10)
    assert rel["n"].sum() == 1000


def test_bootstrap_is_reproducible_and_brackets_estimate():
    rng = np.random.default_rng(10)
    p = rng.uniform(size=3000)
    y = (rng.uniform(size=3000) < p).astype(int)
    a = row_bootstrap(y, p, replicates=60, seed=5)
    b = row_bootstrap(y, p, replicates=60, seed=5)
    assert a == b
    point = roc_auc(y, p)
    assert a["roc_auc"]["lo"] <= point <= a["roc_auc"]["hi"]


def test_cohort_bootstrap_resamples_whole_cohorts():
    rng = np.random.default_rng(11)
    n = 3000
    cohort = np.repeat(np.arange(6), n // 6)
    p = rng.uniform(size=n)
    y = (rng.uniform(size=n) < p).astype(int)
    out = cohort_bootstrap(y, p, cohort, replicates=40, seed=3)
    assert out["roc_auc"]["valid_replicates"] > 0


def test_class_weighting_raises_mean_prediction():
    df = _frame(6000, seed=12)
    plain = fit_pipeline(
        build_pipeline(SCHEMA, ModelSpec(1.0, "none"), seed=42, max_iter=500),
        SCHEMA,
        df,
        df["y"].to_numpy(),
    )
    weighted = fit_pipeline(
        build_pipeline(SCHEMA, ModelSpec(1.0, "balanced"), seed=42, max_iter=500),
        SCHEMA,
        df,
        df["y"].to_numpy(),
    )
    m_plain = predict_proba(plain, SCHEMA, df).mean()
    m_weighted = predict_proba(weighted, SCHEMA, df).mean()
    assert m_weighted > m_plain + 0.1  # reweighting moves the level, as expected


# ---- training pipeline: development only -----------------------------------------


def _write_experiment(root: Path, sample: pd.DataFrame) -> Path:
    (root / "configs").mkdir(parents=True)
    (root / "data" / "processed").mkdir(parents=True)
    shutil.copy(
        ROOT / "configs" / "modelling.toml", root / "configs" / "modelling.toml"
    )
    sample_path = root / "data" / "processed" / "sample.csv"
    sample.to_csv(sample_path, index=False)
    (root / "data" / "processed" / "manifest.json").write_text("{}", encoding="utf-8")
    cfg = """
[experiment]
name = "test"
seed = 42
max_iter = 500
sample = "data/processed/sample.csv"
manifest = "data/processed/manifest.json"
spec = "configs/modelling.toml"

[features]
numeric = ["GrossApproval", "SBAGuaranteedApproval", "TermInMonths"]
log_numeric = ["GrossApproval", "SBAGuaranteedApproval"]
categorical = ["RevolverStatus", "ProcessingMethod", "BorrState", "FranchiseStatus"]

[grid]
alpha = [0.0, 1.0]
class_weight = ["none"]

[selection]
criterion = "validation_log_loss"
threshold_rule = "youden_j_validation"

[bootstrap]
replicates = 10
seed = 42

[paths]
model = "models/test.joblib"
predictions = "data/processed/pred.csv.gz"
reports = "reports/test"
"""
    cfg_path = root / "configs" / "baseline.toml"
    cfg_path.write_text(cfg, encoding="utf-8")
    return cfg_path


def _sample_rows(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = {
        "development": [1995, 2000],
        "validation": [2009],
        "test": [2012],
        "stress": [2015],
    }
    frames = []
    for window, fys in years.items():
        part = _frame(900, seed=seed + len(window))
        part["ApprovalFY"] = rng.choice(fys, size=len(part))
        part["window"] = window
        # Columns the sample always carries; the baseline model does not use them.
        part["NaicsSector"] = rng.choice(["11", "23", "unknown"], size=len(part))
        part["ProjectState"] = rng.choice(["CA", "NY"], size=len(part))
        part["BusinessType"] = rng.choice(["CORPORATION", "INDIVIDUAL"], size=len(part))
        part["BusinessAge"] = rng.choice(["1", "2", "unknown"], size=len(part))
        part["CollateralInd"] = rng.choice(["Y", "N"], size=len(part))
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def test_training_uses_development_rows_only(tmp_path):
    base = _sample_rows(20)
    alt = base.copy()
    # change outcomes in test and stress only; development and validation identical
    later = alt["window"].isin(["test", "stress"])
    alt.loc[later, "y"] = 1 - alt.loc[later, "y"]
    run_a = tmp_path / "a"
    run_b = tmp_path / "b"
    cfg_a = _write_experiment(run_a, base)
    cfg_b = _write_experiment(run_b, alt)
    train_run(cfg_a, run_a)
    train_run(cfg_b, run_b)
    pa, _, _ = load_artifact(run_a / "models" / "test.joblib")
    pb, _, _ = load_artifact(run_b / "models" / "test.joblib")
    np.testing.assert_array_equal(
        pa.named_steps["model"].coef_, pb.named_steps["model"].coef_
    )


def test_training_metadata_records_frozen_inputs(tmp_path):
    base = _sample_rows(21)
    cfg = _write_experiment(tmp_path, base)
    result = train_run(cfg, tmp_path)
    _, schema, meta = load_artifact(tmp_path / "models" / "test.joblib")
    assert meta["training_rows"] == int((base["window"] == "development").sum())
    assert 0.0 < meta["threshold"]["threshold"] < 1.0
    assert meta["features"]["categorical"] == list(schema.categorical)
    assert result["selected"] in {c["model"] for c in result["candidates"]}
