"""Tests for the Stage 3-5 modelling package (synthetic data only)."""

import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import calibration_intercept_slope
from sme_credit.modelling import artifacts, registry
from sme_credit.modelling.calibration import Calibrator, out_of_fold, select_calibration
from sme_credit.modelling.evaluation import (
    categorical_psi,
    fit_logit_line,
    grouped_metrics,
    metrics,
    psi,
    score_psi,
)
from sme_credit.modelling.models import LightGBMModel, LogisticModel, build_model

ROOT = Path(__file__).resolve().parents[1]
FEATURES = {
    "numeric": ["GrossApproval", "SBAGuaranteedApproval", "TermInMonths"],
    "log_numeric": ["GrossApproval", "SBAGuaranteedApproval"],
    "categorical": ["RevolverStatus", "BorrState", "BusinessType"],
}


def _frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    gross = rng.lognormal(11, 1, n)
    df = pd.DataFrame(
        {
            "GrossApproval": gross,
            "SBAGuaranteedApproval": gross * rng.uniform(0.5, 0.85, n),
            "TermInMonths": rng.choice([60.0, 84.0, 120.0, 240.0], n),
            "RevolverStatus": rng.choice(["0", "1"], n),
            "BorrState": rng.choice(["CA", "NY", "TX", "VI"], n),
            "BusinessType": rng.choice(["CORPORATION", "INDIVIDUAL", ""], n),
        }
    )
    eta = (
        -2.5
        + 0.4 * (df["TermInMonths"] < 100)
        + 0.6 * (df["BorrState"] == "VI")
        - 0.2 * (np.log(gross) - 11)
    )
    df["y"] = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype("int8")
    return df


@pytest.fixture(scope="module")
def data():
    return _frame(3000, 1)


@pytest.fixture(scope="module", params=["logistic", "lightgbm"])
def fitted(request, data):
    schema = schema_from_config(FEATURES)
    params = (
        {"alpha": 1.0}
        if request.param == "logistic"
        else {"n_estimators": 50, "num_leaves": 7, "min_child_samples": 20, "n_jobs": 1}
    )
    model = build_model(request.param, schema, params, seed=7)
    return model.fit(data, data["y"].to_numpy())


# ---- models -----------------------------------------------------------------


def test_contributions_sum_to_model_log_odds(fitted, data):
    contrib = fitted.contributions(data.head(200))
    p = fitted.predict_proba(data.head(200))
    np.testing.assert_allclose(
        contrib.sum(axis=1).to_numpy(), np.log(p / (1 - p)), atol=1e-6
    )
    assert set(contrib.columns) == set(
        FEATURES["numeric"] + FEATURES["categorical"]
    ) | {"base"}


def test_unseen_category_gives_finite_probability(fitted, data):
    row = data.head(3).copy()
    row["BorrState"] = "ZZ"  # never seen in training
    p = fitted.predict_proba(row)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()


def test_lightgbm_counts_unseen_categories(data):
    schema = schema_from_config(FEATURES)
    m = LightGBMModel(
        schema, n_estimators=10, num_leaves=3, min_child_samples=20, n_jobs=1
    )
    m.fit(data, data["y"].to_numpy())
    probe = data.head(5).copy()
    probe.loc[probe.index[:2], "BorrState"] = "ZZ"
    assert m.unseen_counts(probe)["BorrState"] == 2


def test_lightgbm_is_deterministic(data):
    schema = schema_from_config(FEATURES)
    kw = dict(n_estimators=40, num_leaves=7, min_child_samples=20, n_jobs=2, seed=3)
    a = LightGBMModel(schema, **kw).fit(data, data["y"].to_numpy())
    b = LightGBMModel(schema, **kw).fit(data, data["y"].to_numpy())
    np.testing.assert_array_equal(a.predict_proba(data), b.predict_proba(data))


def test_invalid_amount_is_rejected_for_every_family(fitted, data):
    bad = data.head(2).copy()
    bad.loc[bad.index[0], "GrossApproval"] = -5.0
    with pytest.raises(ValueError):
        fitted.predict_proba(bad)


def test_unknown_family_is_rejected():
    with pytest.raises(ValueError):
        build_model("forest", schema_from_config(FEATURES), {}, seed=1)


def test_logistic_model_matches_baseline_pipeline(data):
    # The challenger wrapper must not change the baseline maths.
    from sme_credit.baseline.model import (
        ModelSpec,
        build_pipeline,
        fit_pipeline,
        predict_proba,
    )

    schema = schema_from_config(FEATURES)
    ours = LogisticModel(schema, alpha=0.0, seed=1).fit(data, data["y"].to_numpy())
    pipe = build_pipeline(schema, ModelSpec(0.0, "none"), seed=1, max_iter=2000)
    fit_pipeline(pipe, schema, data, data["y"].to_numpy())
    np.testing.assert_allclose(
        ours.predict_proba(data), predict_proba(pipe, schema, data)
    )


# ---- evaluation -------------------------------------------------------------


def test_fast_logit_fit_matches_scikit_learn():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.6, 5000)
    y = (rng.random(5000) < np.clip(p * 0.5, 0, 1)).astype(float)
    a, b = fit_logit_line(np.log(p / (1 - p)), y)
    a2, b2 = calibration_intercept_slope(y, p)
    assert a == pytest.approx(a2, abs=1e-4) and b == pytest.approx(b2, abs=1e-4)


def test_metrics_report_perfect_calibration_for_true_probabilities():
    rng = np.random.default_rng(4)
    p = rng.uniform(0.02, 0.5, 200_000)
    y = (rng.random(len(p)) < p).astype(float)
    m = metrics(y, p)
    assert m["calibration_intercept"] == pytest.approx(0, abs=0.05)
    assert m["calibration_slope"] == pytest.approx(1, abs=0.05)


def test_psi_is_zero_for_identical_and_large_for_shifted():
    assert psi([0.5, 0.5], [0.5, 0.5]) == pytest.approx(0)
    rng = np.random.default_rng(1)
    ref = rng.normal(0, 1, 10000)
    assert score_psi(ref, rng.normal(0, 1, 10000)) < 0.02
    assert score_psi(ref, rng.normal(1.5, 1, 10000)) > 0.25


def test_categorical_psi_accepts_pandas_categoricals():
    a = pd.Series(["x", "y", None], dtype="category")
    b = pd.Series(["x", "x", "y"], dtype="category")
    assert categorical_psi(a, b) > 0


def test_grouped_metrics_skips_small_groups_and_handles_one_class():
    df = pd.DataFrame({"g": ["a"] * 600 + ["b"] * 10})
    y = np.r_[np.zeros(600), np.ones(10)]
    out = grouped_metrics(df, y, np.full(610, 0.1), "g")
    assert out["g"].tolist() == ["a"]
    assert np.isnan(out.loc[0, "roc_auc"])  # one class only


# ---- calibration --------------------------------------------------------------


def test_platt_recovers_a_known_distortion():
    rng = np.random.default_rng(2)
    true_p = rng.uniform(0.01, 0.3, 100_000)
    y = (rng.random(len(true_p)) < true_p).astype(float)
    z = np.log(true_p / (1 - true_p))
    distorted = 1 / (1 + np.exp(-(1.0 + 2.0 * z)))  # too high and too spread
    cal = Calibrator("platt").fit(distorted, y)
    # inverse of z' = 1 + 2z is z = -0.5 + 0.5 z'
    assert cal.params_["a"] == pytest.approx(-0.5, abs=0.05)
    assert cal.params_["b"] == pytest.approx(0.5, abs=0.03)
    np.testing.assert_allclose(cal.transform(distorted), true_p, atol=0.01)


def test_isotonic_output_is_monotone_and_bounded():
    rng = np.random.default_rng(3)
    p = rng.uniform(0, 1, 2000)
    y = (rng.random(2000) < p).astype(float)
    cal = Calibrator("isotonic").fit(p, y)
    grid = np.linspace(0, 1, 101)
    out = cal.transform(grid)
    assert (np.diff(out) >= 0).all()
    assert out.min() > 0 and out.max() < 1


def test_out_of_fold_never_uses_the_held_out_group():
    # Group 2 has a very different base rate; an in-fold fit would absorb it.
    p = np.full(3000, 0.1)
    groups = np.repeat([0, 1, 2], 1000)
    y = np.r_[np.zeros(900), np.ones(100), np.zeros(900), np.ones(100), np.ones(1000)]
    oof = out_of_fold(p, y, groups, "isotonic")
    assert oof[groups == 2].max() < 0.2  # learned only from groups 0 and 1 (10% rate)


def test_select_calibration_prefers_platt_for_a_shifted_score():
    rng = np.random.default_rng(5)
    true_p = rng.uniform(0.01, 0.2, 60_000)
    y = (rng.random(len(true_p)) < true_p).astype(float)
    shifted = np.clip(true_p * 3, 0, 0.99)
    sel = select_calibration(
        shifted, y, np.repeat([0, 1, 2], 20_000), ["none", "platt", "isotonic"]
    )
    assert sel["chosen"] in {"platt", "isotonic"}
    assert sel["oof_log_loss"]["none"] > sel["oof_log_loss"][sel["chosen"]]


def test_select_calibration_requires_two_groups():
    with pytest.raises(ValueError):
        select_calibration(np.full(10, 0.1), np.zeros(10), np.zeros(10), ["none"])


def test_unknown_calibration_method_is_rejected():
    with pytest.raises(ValueError):
        Calibrator("beta").fit(np.full(5, 0.1), np.zeros(5))


# ---- artifacts and registry ----------------------------------------------------


def test_artifact_round_trip_and_tamper_refusal(tmp_path, data):
    schema = schema_from_config(FEATURES)
    model = LogisticModel(schema, alpha=1.0).fit(data, data["y"].to_numpy())
    path = tmp_path / "m.joblib"
    artifacts.save({"model": model}, path, {"id": "m"})
    payload, meta = artifacts.load(path)
    np.testing.assert_array_equal(
        payload["model"].predict_proba(data), model.predict_proba(data)
    )
    assert meta["versions"]["sklearn"]
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(RuntimeError, match="SHA-256"):
        artifacts.load(path)


def test_artifact_from_other_library_version_is_refused(tmp_path):
    path = tmp_path / "m.joblib"
    artifacts.save({"x": 1}, path, {})
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text())
    meta["versions"]["lightgbm"] = "0.0.1"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="lightgbm"):
        artifacts.load(path)


def _record(rid: str, status: str = "challenger") -> dict:
    return {
        "id": rid,
        "family": "logistic",
        "status": status,
        "training_window": [1991, 2003],
        "features": {},
        "validation": {"log_loss": 0.2, "roc_auc": 0.7, "brier": 0.05},
    }


def test_registry_upsert_replaces_and_labels_test_protocol(tmp_path):
    path = tmp_path / "registry.json"
    registry.upsert(path, _record("a"))
    registry.upsert(path, _record("a", "champion"))
    registry.upsert(path, _record("b"))
    records = registry.load(path)
    assert [r["id"] for r in records] == ["a", "b"]
    assert records[0]["status"] == "champion"
    assert all("inspected" in r["test_protocol"] for r in records)
    assert "exploratory" in path.with_suffix(".md").read_text()


def test_registry_rejects_incomplete_or_unknown_status(tmp_path):
    with pytest.raises(ValueError):
        registry.upsert(tmp_path / "r.json", {"id": "x"})
    with pytest.raises(ValueError):
        registry.upsert(tmp_path / "r.json", _record("x", "best"))


# ---- end to end on a synthetic sample --------------------------------------------


def _synthetic_sample(seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    years = {
        "development": [1995, 2000, 2005],
        "validation": [2009, 2010, 2011],
        "test": [2012],
        "stress": [2015],
    }
    frames = []
    for i, (window, fys) in enumerate(years.items()):
        part = _frame(1200, seed + i)
        part["ApprovalFY"] = rng.choice(fys, size=len(part))
        part["window"] = window
        part["source_file"] = "synthetic.csv"
        part["source_row"] = np.arange(len(part)) + 10_000 * i
        part["ProcessingMethod"] = rng.choice(
            ["7a General", "Preferred Lenders Program"], len(part)
        )
        part["ProjectState"] = part["BorrState"]
        part["FranchiseStatus"] = rng.choice(["coded", "unknown"], len(part))
        part["NaicsSector"] = rng.choice(["11", "23", "unknown"], len(part))
        part["BusinessAge"] = "unknown"
        part["CollateralInd"] = "N"
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def _write_project(root: Path, sample: pd.DataFrame) -> Path:
    (root / "configs").mkdir(parents=True)
    (root / "data").mkdir()
    shutil.copy(
        ROOT / "configs" / "modelling.toml", root / "configs" / "modelling.toml"
    )
    sample.to_csv(root / "data" / "sample.csv", index=False)
    cfg = (ROOT / "configs" / "experiments.toml").read_text()
    cfg = cfg.replace(
        '"data/processed/sba_7a_modelling_sample.csv.gz"', '"data/sample.csv"'
    )
    cfg = cfg.replace("n_estimators = [200, 500]", "n_estimators = [20]")
    cfg = cfg.replace("num_leaves = [15, 63]", "num_leaves = [7]")
    cfg = cfg.replace("min_child_samples = [500]", "min_child_samples = [20]")
    cfg = cfg.replace("alpha = [0.0, 1.0, 10.0, 100.0]", "alpha = [1.0]")
    path = root / "configs" / "experiments.toml"
    path.write_text(cfg)
    return path


@pytest.fixture(scope="module")
def e2e(tmp_path_factory):
    from sme_credit.modelling.run import run

    base = _synthetic_sample(11)
    flipped = base.copy()
    later = flipped["window"].isin(["test", "stress"])
    flipped.loc[later, "y"] = 1 - flipped.loc[later, "y"]
    outs = {}
    for name, sample in (("base", base), ("flipped", flipped)):
        root = tmp_path_factory.mktemp(name)
        cfg = _write_project(root, sample)
        outs[name] = (root, run(root, cfg, replicates=5, log=lambda m: None))
    return outs


def test_end_to_end_writes_reports_registry_and_artifacts(e2e):
    root, result = e2e["base"]
    assert result["champion"] in result["models"]
    for name in (
        "candidates.csv",
        "by_year.csv",
        "segments.csv",
        "reliability.csv",
        "ablation.csv",
        "drift_score.csv",
        "explanations_global.csv",
        "results.json",
    ):
        assert (root / "reports/phase3" / name).exists(), name
    records = registry.load(root / "reports/experiments/registry.json")
    assert sum(r["status"] == "champion" for r in records) == 1
    payload, _ = artifacts.load(root / "models/phase3" / f"{result['champion']}.joblib")
    assert {"model", "calibrator"} <= set(payload)


def test_test_and_stress_outcomes_cannot_change_any_decision(e2e):
    # Flipping every test and stress label must leave selection, calibration,
    # thresholds and validation metrics unchanged.
    (_, a), (_, b) = e2e["base"], e2e["flipped"]
    assert a["champion"] == b["champion"]
    for mid in a["models"]:
        ma, mb = a["models"][mid], b["models"][mid]
        assert ma["params"] == mb["params"]
        assert ma["calibration"] == mb["calibration"]
        assert ma["calibrator_params"] == mb["calibrator_params"]
        assert ma["threshold_validation_youden"] == mb["threshold_validation_youden"]
        assert (
            ma["windows"]["validation"]["calibrated"]
            == mb["windows"]["validation"]["calibrated"]
        )
        assert (
            ma["windows"]["test"]["calibrated"] != mb["windows"]["test"]["calibrated"]
        )


def test_training_rows_respect_the_window(e2e):
    root, result = e2e["base"]
    rows = {m: v["training_rows"] for m, v in result["models"].items()}
    sample = pd.read_csv(root / "data/sample.csv")
    dev = sample[sample.window == "development"]
    assert rows["logistic_primary"] == int((dev.ApprovalFY <= 2003).sum())
    assert rows["logistic_full"] == len(dev)


# ---- leakage screen --------------------------------------------------------------


def test_leakage_screen_flags_a_planted_outcome_field(data):
    from sme_credit.modelling.leakage import LeakageError, enforce, screen

    train, valid = data.iloc[:2000].copy(), data.iloc[2000:].copy()
    rng = np.random.default_rng(9)
    for part in (train, valid):
        # a "term" that is a whole number of years unless the loan defaulted
        part["TermInMonths"] = np.where(
            part["y"] == 1, rng.choice([53.0, 67.0], len(part)), 84.0
        )
    feats = {
        "numeric": ["GrossApproval", "TermInMonths"],
        "log_numeric": [],
        "categorical": ["BorrState"],
    }
    result = screen(train, valid, feats, n_jobs=1).set_index("feature")
    assert result.loc["TermInMonths", "validation_roc_auc"] > 0.95
    assert result.loc["BorrState", "validation_roc_auc"] < 0.80
    with pytest.raises(LeakageError, match="TermInMonths"):
        enforce(result.reset_index())


def test_leakage_screen_passes_clean_features(data):
    from sme_credit.modelling.leakage import enforce, screen

    feats = {
        "numeric": ["GrossApproval"],
        "log_numeric": [],
        "categorical": ["RevolverStatus"],
    }
    enforce(screen(data.iloc[:2000], data.iloc[2000:], feats, n_jobs=1))


def test_term_roundness_table():
    from sme_credit.modelling.leakage import term_roundness_by_outcome

    df = pd.DataFrame(
        {
            "window": ["validation"] * 4,
            "y": [0, 0, 1, 1],
            "TermInMonths": [84, 120, 53, 84],
        }
    )
    out = term_roundness_by_outcome(df).set_index("defaulted")
    assert out.loc[0, "share_non_whole_year"] == 0.0
    assert out.loc[1, "share_non_whole_year"] == 0.5


def test_artifact_refuses_classes_defined_in_main(tmp_path):
    # Regression: the Bayesian artifact was pickled as __main__.Posterior when
    # run with `python -m`, and the app could not load it.
    stranded = type("Stranded", (), {"__module__": "__main__"})()
    with pytest.raises(ValueError, match="__main__"):
        artifacts.save({"model": stranded}, tmp_path / "m.joblib", {"id": "x"})
    assert not (tmp_path / "m.joblib").exists()


def test_new_category_does_not_inflate_seen_level_psi():
    # Regression (monitoring defect): the legacy categorical_psi normalised over the
    # union of levels, so an 8% category absent from the reference scored about 1.46
    # on its own. The seen-level PSI must not treat that mass as drift in the seen mix.
    from sme_credit.modelling.evaluation import categorical_psi, categorical_psi_seen

    ref = pd.Series(["A"] * 500 + ["B"] * 500)
    cur = pd.Series(["A"] * 460 + ["B"] * 460 + ["NEW"] * 80)
    assert categorical_psi(ref, cur) > 1.0  # the artefact being fixed
    assert categorical_psi_seen(ref, cur) < 0.01


def test_seen_level_psi_still_detects_a_genuine_shift_in_seen_levels():
    from sme_credit.modelling.evaluation import categorical_psi_seen

    ref = pd.Series(["A"] * 500 + ["B"] * 500)
    cur = pd.Series(["A"] * 800 + ["B"] * 200)
    assert categorical_psi_seen(ref, cur) > 0.25


def test_total_variation_counts_vanished_and_new_levels():
    from sme_credit.modelling.evaluation import categorical_tvd

    ref = pd.Series(["A"] * 500 + ["B"] * 500)
    # B vanishes and NEW appears, each with mass 0.5: TVD = 0.5 * (0.5 + 0.5) = 0.5
    cur = pd.Series(["A"] * 500 + ["NEW"] * 500)
    assert categorical_tvd(ref, cur) == pytest.approx(0.5)
    assert categorical_tvd(ref, ref.copy()) == pytest.approx(0.0)


def test_seen_level_psi_is_zero_for_identical_mix():
    from sme_credit.modelling.evaluation import categorical_psi_seen

    ref = pd.Series(["A"] * 300 + ["B"] * 700)
    assert categorical_psi_seen(ref, ref.copy()) == pytest.approx(0.0, abs=1e-12)
