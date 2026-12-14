"""Diagnosis of out-of-time miscalibration in the baseline (Phase 2, v1 investigation).

This module answers one question: why did the v1 baseline predict about 21.8% on the
primary test window when 3.55% of loans defaulted? Every check is a small, testable
function. ``run`` writes the evidence to ``reports/phase2_diagnosis/``.

The checks separate four explanations:
- implementation defect (target or inference wrong),
- covariate shift (inputs moved),
- concept drift (the input-outcome relationship moved),
- prior shift (the base rate moved, with the relationship unchanged).

Nothing here chooses a model on test data. Candidate comparisons are reported with
validation metrics first; test columns are shown for transparency only.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.features import (
    FeatureSchema,
    prepare_frame,
    schema_from_config,
)
from sme_credit.baseline.metrics import (
    brier,
    calibration_intercept_slope,
    logloss,
    roc_auc,
)
from sme_credit.baseline.model import (
    ModelSpec,
    build_pipeline,
    fit_pipeline,
    predict_proba,
)

WINDOWS = ["development", "validation", "test", "stress"]
HORIZON_YEARS = 5


# ---------------------------------------------------------------------------
# 1. Target verification (independent of sme_credit.labels)
# ---------------------------------------------------------------------------
def independent_primary_target(frame: pd.DataFrame) -> pd.Series:
    """Five-year charge-off target, written again from the rule text.

    Returns 1.0 (charged off within 5 years of first disbursement), 0.0 (paid in full,
    or charged off after the horizon), or NaN (excluded). It deliberately does not
    import sme_credit.labels, so that agreement is evidence, not a tautology.
    """
    status = frame["LoanStatus"].astype(str).str.strip().replace({"P I F": "PIF"})
    asof = pd.to_datetime(frame["AsOfDate"], errors="coerce")
    disb = pd.to_datetime(frame["FirstDisbursementDate"], errors="coerce")
    chg = pd.to_datetime(frame["ChargeOffDate"], errors="coerce")
    horizon_end = disb + pd.DateOffset(years=HORIZON_YEARS)
    included = (horizon_end <= asof) & disb.notna() & status.isin(["CHGOFF", "PIF"])
    y = pd.Series(np.nan, index=frame.index, dtype="float64")
    y[included & (status == "PIF")] = 0.0
    # A charge-off date after the as-of date, or before disbursement, is an anomaly.
    # The primary policy excludes it; it is not an outcome.
    charged = (
        included & (status == "CHGOFF") & chg.notna() & (chg <= asof) & (chg >= disb)
    )
    y[charged & (chg <= horizon_end)] = 1.0
    y[charged & (chg > horizon_end)] = 0.0
    return y


def compare_targets(sample_y: pd.Series, independent_y: pd.Series) -> dict[str, int]:
    both = independent_y.notna()
    return {
        "rows": int(len(sample_y)),
        "rows_with_independent_label": int(both.sum()),
        "disagreements": int((sample_y[both] != independent_y[both]).sum()),
    }


# ---------------------------------------------------------------------------
# 2. Benchmarks
# ---------------------------------------------------------------------------
def constant_benchmarks(y: np.ndarray, constant: float) -> dict[str, float]:
    """Brier and log loss of predicting one fixed probability for every row."""
    p = np.full(len(y), float(constant))
    return {"brier": brier(y, p), "logloss": logloss(y, p)}


# ---------------------------------------------------------------------------
# 3. Calibration by approval year
# ---------------------------------------------------------------------------
def yearly_calibration(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    out = df[["window", "ApprovalFY", "y"]].assign(p=p)
    table = out.groupby(["window", "ApprovalFY"]).agg(
        rows=("y", "size"),
        observed_rate=("y", "mean"),
        mean_predicted=("p", "mean"),
    )
    table["gap_predicted_minus_observed"] = (
        table["mean_predicted"] - table["observed_rate"]
    )
    return table.reset_index()


# ---------------------------------------------------------------------------
# 4. Drift: covariate and missingness
# ---------------------------------------------------------------------------
def total_variation(a: pd.Series, b: pd.Series) -> float:
    """Half the L1 distance between two discrete distributions (0 same, 1 disjoint)."""
    levels = a.index.union(b.index)
    return float(
        0.5
        * np.abs(
            a.reindex(levels, fill_value=0) - b.reindex(levels, fill_value=0)
        ).sum()
    )


def categorical_drift(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for col in columns:
        shares = df.groupby("window")[col].apply(
            lambda s: s.fillna("MISSING").astype(str).value_counts(normalize=True)
        )
        dev = shares.loc["development"]
        present = set(df["window"].unique())
        for w in [w for w in WINDOWS[1:] if w in present]:
            rows.append(
                {
                    "feature": col,
                    "window": w,
                    "tv_vs_development": total_variation(dev, shares.loc[w]),
                }
            )
    return pd.DataFrame(rows)


def numeric_drift(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    rows = []
    for w in WINDOWS:
        sub = df[df["window"] == w]
        for col in columns:
            rows.append(
                {
                    "feature": col,
                    "window": w,
                    "median": float(sub[col].median()),
                    "missing_share": float(sub[col].isna().mean()),
                }
            )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 5. Decomposition of the linear predictor
# ---------------------------------------------------------------------------
def _original_feature(name: str, schema: FeatureSchema) -> str:
    rest = name.split("__", 1)[1] if "__" in name else name
    matches = [
        c
        for c in schema.numeric + schema.categorical
        if rest == c or rest.startswith(c + "_")
    ]
    return max(matches, key=len) if matches else rest


def decompose_logit(
    pipe, schema: FeatureSchema, df: pd.DataFrame
) -> tuple[pd.DataFrame, float]:
    """Mean contribution of each original feature to the log-odds, by window.

    The contributions plus the intercept sum exactly to the decision function. The
    returned float is the largest absolute gap between that sum and the library value,
    which must be numerically zero.
    """
    pre = pipe.named_steps["preprocess"]
    clf = pipe.named_steps["model"]
    Z = pre.transform(prepare_frame(df, schema))
    Z = np.asarray(Z.toarray() if hasattr(Z, "toarray") else Z, dtype=float)
    contrib = Z * clf.coef_.ravel()
    names = pre.get_feature_names_out()
    groups = np.array([_original_feature(n, schema) for n in names])
    reconstructed = contrib.sum(axis=1) + clf.intercept_[0]
    gap = float(np.max(np.abs(reconstructed - clf.decision_function(Z))))

    rows = {}
    windows = df["window"].to_numpy()
    for w in [w for w in WINDOWS if (windows == w).any()]:
        m = windows == w
        rec = {"intercept": float(clf.intercept_[0])}
        for g in pd.unique(groups):
            rec[g] = float(contrib[m][:, groups == g].sum(axis=1).mean())
        rows[w] = rec
    return pd.DataFrame(rows), gap


# ---------------------------------------------------------------------------
# 6. Ablations and training-window candidates
# ---------------------------------------------------------------------------
def fit_and_score(
    df: pd.DataFrame,
    features: dict[str, list[str]],
    spec: ModelSpec,
    *,
    seed: int,
    max_iter: int,
    train_mask: np.ndarray | None = None,
) -> tuple[dict[str, dict[str, float]], Any]:
    """Fit on development rows (or a subset of them) and score every window."""
    schema = schema_from_config(features)
    dev = df["window"].to_numpy() == "development"
    train = dev if train_mask is None else (dev & train_mask)
    train_df = df.loc[train]
    pipe = build_pipeline(schema, spec, seed=seed, max_iter=max_iter)
    fit_pipeline(pipe, schema, train_df, train_df["y"].to_numpy())
    scores: dict[str, dict[str, float]] = {}
    for w in WINDOWS:
        sub = df[df["window"] == w]
        y = sub["y"].to_numpy()
        p = predict_proba(pipe, schema, sub)
        intercept, slope = calibration_intercept_slope(y, p)
        scores[w] = {
            "rows": float(len(y)),
            "observed_rate": float(y.mean()),
            "mean_predicted": float(p.mean()),
            "roc_auc": roc_auc(y, p),
            "brier": brier(y, p),
            "logloss": logloss(y, p),
            "cal_intercept": intercept,
            "cal_slope": slope,
        }
    return scores, pipe


def with_categorical(
    base: dict[str, list[str]], categorical: list[str]
) -> dict[str, list[str]]:
    """Copy of a feature config with another categorical list (numeric unchanged)."""
    feats = copy.deepcopy(base)
    feats["categorical"] = list(categorical)
    return feats


def ablation_table(
    df: pd.DataFrame,
    base_features: dict[str, list[str]],
    spec: ModelSpec,
    *,
    seed: int,
    max_iter: int,
    v1_features: dict[str, list[str]],
) -> pd.DataFrame:
    """One row per variant and window. Validation decides; test is shown only."""
    v2_cat = list(base_features["categorical"])
    variants: dict[str, tuple[dict[str, list[str]], np.ndarray | None]] = {
        "v1_reference (includes BusinessAge, CollateralInd)": (v1_features, None),
        "v2_current": (base_features, None),
        "v2 + CollateralInd (sensitivity)": (
            with_categorical(base_features, v2_cat + ["CollateralInd"]),
            None,
        ),
        "v2 + BusinessAge (sensitivity)": (
            with_categorical(base_features, v2_cat + ["BusinessAge"]),
            None,
        ),
        "v2 trained on FY1991-2003 only (candidate window)": (
            base_features,
            (df["ApprovalFY"] <= 2003).to_numpy(),
        ),
    }
    rows = []
    for name, (feats, mask) in variants.items():
        scores, _ = fit_and_score(
            df, feats, spec, seed=seed, max_iter=max_iter, train_mask=mask
        )
        for w in ["validation", "test", "stress"]:
            rows.append({"variant": name, "window": w, **scores[w]})
    return pd.DataFrame(rows)


def era_default_rates(df: pd.DataFrame, column: str, years: range) -> pd.DataFrame:
    sub = df[df["ApprovalFY"].isin(list(years))]
    return (
        sub.groupby(["ApprovalFY", column])["y"].agg(["size", "mean"]).unstack(column)
    )


# ---------------------------------------------------------------------------
# 7. Entry point
# ---------------------------------------------------------------------------
def run(
    root: Path, cfg: dict[str, Any], *, model_path: Path, out_dir: Path
) -> dict[str, Any]:
    """Write the diagnosis reports from the sample, the model and the raw-free file."""
    from sme_credit.baseline.model import load_artifact
    from sme_credit.dataset import load_sample

    out_dir.mkdir(parents=True, exist_ok=True)
    features = cfg["features"]
    exp = cfg["experiment"]
    pipe, schema, meta = load_artifact(model_path)
    df = load_sample(root / exp["sample"])
    p = predict_proba(pipe, schema, df)
    spec = ModelSpec(**meta["selected_model"])
    result: dict[str, Any] = {
        "model": meta["artifact"],
        "selected_model": meta["selected_model"],
    }

    # 1. Target verification against the de-identified file (independent recomputation)
    deid = pd.read_csv(
        root / "data/interim/sba_7a_deidentified.csv.gz",
        usecols=[
            "source_file",
            "source_row",
            "AsOfDate",
            "LoanStatus",
            "FirstDisbursementDate",
            "ChargeOffDate",
        ],
        low_memory=False,
    )
    indep = independent_primary_target(deid)
    deid["y_independent"] = indep
    key = df[["source_file", "source_row", "y"]].merge(
        deid[["source_file", "source_row", "y_independent"]],
        on=["source_file", "source_row"],
        how="left",
        validate="one_to_one",
    )
    result["target_check"] = compare_targets(key["y"], key["y_independent"])
    del deid

    # 2. Inference check: stored predictions must match a fresh recomputation
    stored = pd.read_csv(root / cfg["paths"]["predictions"], usecols=["p_hat"])[
        "p_hat"
    ].to_numpy()
    result["inference_max_abs_diff"] = float(np.max(np.abs(stored - p)))

    # 3. Benchmarks (constant development-rate predictor)
    dev_rate = float(df.loc[df.window == "development", "y"].mean())
    bench = {}
    for w in WINDOWS:
        y = df.loc[df.window == w, "y"].to_numpy()
        bench[w] = {
            "observed_rate": float(y.mean()),
            "model_brier": brier(y, p[(df.window == w).to_numpy()]),
            "model_logloss": logloss(y, p[(df.window == w).to_numpy()]),
            **{
                f"const_dev_{k}": v for k, v in constant_benchmarks(y, dev_rate).items()
            },
        }
    result["benchmarks"] = {"development_rate": dev_rate, "by_window": bench}
    pd.DataFrame(bench).T.to_csv(out_dir / "benchmarks.csv")

    # 4. Year-by-year calibration
    yearly_calibration(df, p).to_csv(out_dir / "calibration_by_year.csv", index=False)

    # 5. Drift
    cat_cols = list(features["categorical"]) + ["CollateralInd", "BusinessAge"]
    categorical_drift(df, cat_cols).to_csv(
        out_dir / "categorical_drift.csv", index=False
    )
    numeric_drift(df, features["numeric"]).to_csv(
        out_dir / "numeric_drift.csv", index=False
    )

    # 6. Decomposition of the fitted model's linear predictor
    dec, gap = decompose_logit(pipe, schema, df)
    dec.to_csv(out_dir / "logit_decomposition.csv")
    result["decomposition_identity_max_gap"] = gap

    # 7. Era-coded categories
    era_default_rates(df, "CollateralInd", range(1995, 2017)).to_csv(
        out_dir / "collateral_default_by_year.csv"
    )
    era_default_rates(df, "BusinessAge", range(1991, 2017)).to_csv(
        out_dir / "business_age_default_by_year.csv"
    )

    # 8. Ablations and training-window candidates (decision by validation, not test)
    v1 = copy.deepcopy(features)
    v1["categorical"] = list(features["categorical"]) + ["BusinessAge", "CollateralInd"]
    ab = ablation_table(
        df,
        features,
        spec,
        seed=cfg["experiment"]["seed"],
        max_iter=cfg["experiment"]["max_iter"],
        v1_features=v1,
    )
    ab.to_csv(out_dir / "ablation.csv", index=False)

    # 9. Decomposition of the v1 reference (same features and spec as the v1 baseline)
    _, v1_pipe = fit_and_score(df, v1, spec, seed=exp["seed"], max_iter=exp["max_iter"])
    dec_v1, gap_v1 = decompose_logit(v1_pipe, schema_from_config(v1), df)
    dec_v1.to_csv(out_dir / "logit_decomposition_v1_reference.csv")
    result["decomposition_identity_max_gap_v1"] = gap_v1

    (out_dir / "diagnosis_summary.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    return result


def main() -> int:
    import tomllib

    root = Path(".")
    cfg = tomllib.loads((root / "configs/baseline.toml").read_text(encoding="utf-8"))
    result = run(
        root,
        cfg,
        model_path=root / cfg["paths"]["model"],
        out_dir=root / cfg["paths"]["diagnosis"],
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "target_check",
                    "inference_max_abs_diff",
                    "decomposition_identity_max_gap",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
