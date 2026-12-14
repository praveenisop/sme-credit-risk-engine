"""Run the Stage 3-5 experiments end to end.

    uv run --locked python -m sme_credit.modelling.run [--bootstrap N]

Steps (validation decides everything; test is exploratory):
1. Fit every candidate (logistic L2 grid, LightGBM grid) on development rows inside
   each training window (primary FY1991-2003, full FY1991-2008).
2. For each (family, window), keep the candidate with the lowest validation log loss.
3. For each of those finalists, choose a calibrator (none / Platt / isotonic) by
   leave-one-approval-year-out log loss within validation.
4. Champion = finalist with the lowest out-of-fold calibrated validation log loss.
5. Evaluate finalists on validation (out-of-fold calibrated), test (exploratory) and
   stress (informational): metrics, bootstrap intervals, per-year and segment tables,
   reliability, drift, explanations, ablation and the NAICS sensitivity.
6. Save artifacts and upsert the experiment registry.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import confusion_at, youden_threshold
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts, leakage, registry
from sme_credit.modelling.calibration import out_of_fold, select_calibration
from sme_credit.modelling.evaluation import (
    bootstrap,
    categorical_psi,
    grouped_metrics,
    metrics,
    reliability_table,
    score_psi,
)
from sme_credit.modelling.models import build_model

EVAL_WINDOWS = ["validation", "test", "stress"]


def load_config(path: Path) -> dict[str, Any]:
    return tomllib.loads(Path(path).read_text(encoding="utf-8"))


def param_grid(section: dict[str, list]) -> list[dict[str, Any]]:
    keys = sorted(section)
    return [
        dict(zip(keys, combo, strict=True))
        for combo in itertools.product(*(section[k] for k in keys))
    ]


def training_mask(df: pd.DataFrame, dev: np.ndarray, window: list[int]) -> np.ndarray:
    fy = df["ApprovalFY"].to_numpy()
    return dev & (fy >= window[0]) & (fy <= window[1])


def candidate_id(family: str, window: str, params: dict[str, Any]) -> str:
    body = ",".join(
        f"{k}={v:g}" if isinstance(v, float) else f"{k}={v}"
        for k, v in sorted(params.items())
    )
    return f"{family}|{window}|{body}"


def fit_candidates(df, masks, cfg, schema, seed, n_jobs, log):
    """Fit every grid candidate; return rows with validation metrics and the models."""
    val = df[masks["validation"]]
    y_val = val["y"].to_numpy()
    rows, models = [], {}
    for window, bounds in cfg["training_windows"].items():
        train = df[training_mask(df, masks["development"], bounds)]
        y_tr = train["y"].to_numpy()
        for family in ("logistic", "lightgbm"):
            for params in param_grid(cfg[family]):
                if family == "lightgbm":
                    params = {**params, "n_jobs": n_jobs}
                t0 = time.perf_counter()
                model = build_model(family, schema, params, seed).fit(train, y_tr)
                p_val = model.predict_proba(val)
                cid = candidate_id(family, window, model.params)
                m = metrics(y_val, p_val)
                rows.append(
                    {
                        "candidate": cid,
                        "family": family,
                        "window": window,
                        **model.params,
                        "training_rows": int(len(train)),
                        "training_rate": float(y_tr.mean()),
                        "fit_seconds": round(time.perf_counter() - t0, 1),
                        **{f"val_{k}": v for k, v in m.items()},
                    }
                )
                models[cid] = model
                log(f"{cid}: val log loss {m['log_loss']:.5f} auc {m['roc_auc']:.4f}")
    return pd.DataFrame(rows), models


def evaluate_model(df, masks, model, calibrator_sel, *, replicates, seed):
    """Calibrated metrics per window, with row-bootstrap intervals."""
    val = df[masks["validation"]]
    p_val_raw = model.predict_proba(val)
    groups = val["ApprovalFY"].to_numpy()
    p_val_oof = out_of_fold(
        p_val_raw, val["y"].to_numpy(), groups, calibrator_sel["chosen"]
    )
    cal = calibrator_sel["calibrator"]
    preds = {"validation": (p_val_raw, p_val_oof)}
    for w in ("test", "stress"):
        raw = model.predict_proba(df[masks[w]])
        preds[w] = (raw, cal.transform(raw))
    threshold = youden_threshold(val["y"].to_numpy(), p_val_oof)
    out = {}
    for w, (raw, calp) in preds.items():
        y = df.loc[masks[w], "y"].to_numpy()
        out[w] = {
            "raw": metrics(y, raw),
            "calibrated": metrics(y, calp),
            "calibrated_ci95": bootstrap(y, calp, replicates=replicates, seed=seed)
            if replicates
            else None,
            "confusion_at_validation_threshold": confusion_at(
                y, calp, threshold["threshold"]
            ),
        }
    return out, preds, threshold


def _window_frame(df, masks, w):
    return df[masks[w]]


def per_year(df, masks, preds, model_id):
    rows = []
    for w, (raw, calp) in preds.items():
        sub = _window_frame(df, masks, w)
        frame = pd.DataFrame(
            {
                "ApprovalFY": sub["ApprovalFY"].to_numpy(),
                "y": sub["y"].to_numpy(),
                "raw": raw,
                "cal": calp,
            }
        )
        for fy, part in frame.groupby("ApprovalFY"):
            m = metrics(part["y"].to_numpy(), part["cal"].to_numpy())
            rows.append(
                {
                    "model": model_id,
                    "window": w,
                    "ApprovalFY": int(fy),
                    "rows": len(part),
                    "observed_rate": m["default_rate"],
                    "mean_predicted_raw": float(part["raw"].mean()),
                    "mean_predicted_calibrated": m["mean_predicted"],
                    "roc_auc": m["roc_auc"],
                    "brier_calibrated": m["brier"],
                }
            )
    return pd.DataFrame(rows)


def segments(df, masks, preds, train, model_id):
    size_edges = np.unique(
        np.quantile(train["GrossApproval"].dropna(), [0, 0.2, 0.4, 0.6, 0.8, 1.0])
    )
    size_edges[0], size_edges[-1] = -np.inf, np.inf
    tables = []
    for w in ("validation", "test"):
        sub = _window_frame(df, masks, w).copy()
        sub["size_band"] = pd.cut(sub["GrossApproval"], size_edges).astype(str)
        y, calp = sub["y"].to_numpy(), preds[w][1]
        for col in (
            "BusinessType",
            "ProcessingMethod",
            "FranchiseStatus",
            "RevolverStatus",
            "size_band",
        ):
            t = grouped_metrics(sub, y, calp, col).rename(columns={col: "level"})
            t.insert(0, "segment", col)
            t.insert(0, "window", w)
            tables.append(t)
    out = pd.concat(tables, ignore_index=True)
    out.insert(0, "model", model_id)
    return out


def drift(df, masks, model, train, schema):
    p_train = model.predict_proba(train)
    score_rows, feat_rows = [], []
    for w in EVAL_WINDOWS:
        sub = _window_frame(df, masks, w)
        score_rows.append(
            {
                "window": w,
                "score_psi_vs_training": score_psi(p_train, model.predict_proba(sub)),
            }
        )
        for c in schema.numeric:
            feat_rows.append(
                {
                    "window": w,
                    "feature": c,
                    "psi_vs_training": score_psi(
                        train[c].to_numpy(), sub[c].to_numpy()
                    ),
                }
            )
        for c in schema.categorical:
            feat_rows.append(
                {
                    "window": w,
                    "feature": c,
                    "psi_vs_training": categorical_psi(train[c], sub[c]),
                }
            )
    return pd.DataFrame(score_rows), pd.DataFrame(feat_rows)


def explanations(df, masks, model, train, seed, n=20000):
    rng = np.random.default_rng(seed)
    rows = []
    frames = {
        "training": train,
        **{w: _window_frame(df, masks, w) for w in EVAL_WINDOWS},
    }
    for w, sub in frames.items():
        idx = rng.choice(len(sub), size=min(n, len(sub)), replace=False)
        contrib = model.contributions(sub.iloc[idx])
        for c in contrib.columns:
            rows.append(
                {
                    "window": w,
                    "feature": c,
                    "mean_abs_contribution": float(contrib[c].abs().mean()),
                    "mean_contribution": float(contrib[c].mean()),
                }
            )
    return pd.DataFrame(rows)


def ablation(df, masks, cfg, family, params, window_bounds, seed, calibration="none"):
    """Refit the champion specification without each feature (and with NAICS).

    Ranked by out-of-fold calibrated validation log loss (the selection criterion).
    Raw log loss is also kept, but for a model trained on a different base rate it is
    dominated by the level, not by what a feature adds.
    """
    base = cfg["features"]
    val = df[masks["validation"]]
    y_val = val["y"].to_numpy()
    groups = val["ApprovalFY"].to_numpy()
    train = df[training_mask(df, masks["development"], window_bounds)]
    variants = {"all_features": base}
    for c in base["numeric"] + base["categorical"]:
        v = {
            "numeric": [x for x in base["numeric"] if x != c],
            "log_numeric": [x for x in base["log_numeric"] if x != c],
            "categorical": [x for x in base["categorical"] if x != c],
        }
        variants[f"drop_{c}"] = v
    naics = cfg["sensitivity"]["naics_feature"]
    variants[f"add_{naics}"] = {**base, "categorical": base["categorical"] + [naics]}
    rows = []
    for name, feats in variants.items():
        schema = schema_from_config(feats)
        model = build_model(family, schema, params, seed).fit(
            train, train["y"].to_numpy()
        )
        p_raw = model.predict_proba(val)
        m = metrics(y_val, p_raw)
        oof = metrics(y_val, out_of_fold(p_raw, y_val, groups, calibration))
        rows.append(
            {
                "variant": name,
                **{f"val_{k}": v for k, v in m.items()},
                "val_log_loss_oof_calibrated": oof["log_loss"],
                "val_brier_oof_calibrated": oof["brier"],
            }
        )
    out = pd.DataFrame(rows)
    ref = out.set_index("variant").loc["all_features"]
    out["delta_val_log_loss_calibrated"] = (
        out["val_log_loss_oof_calibrated"] - ref["val_log_loss_oof_calibrated"]
    )
    out["delta_val_log_loss_raw"] = out["val_log_loss"] - ref["val_log_loss"]
    return out


def run_ablation(root: Path, cfg_path: Path) -> pd.DataFrame:
    """Re-run only the ablation, from the champion recorded in results.json."""
    cfg = load_config(cfg_path)
    exp = cfg["experiment"]
    res = json.loads(
        (root / exp["reports"] / "results.json").read_text(encoding="utf-8")
    )
    champ = res["models"][res["champion"]]
    params = dict(champ["params"])
    if champ["family"] == "lightgbm":
        params["n_jobs"] = exp["n_jobs"]
    df = load_sample(root / exp["sample"])
    masks = split_masks(df, windows_from_spec(load_spec(root / exp["spec"])))
    out = ablation(
        df,
        masks,
        cfg,
        champ["family"],
        params,
        champ["training_window"],
        exp["seed"],
        champ["calibration"],
    )
    out.to_csv(root / exp["reports"] / "ablation.csv", index=False)
    return out


def legacy_records(root: Path) -> list[dict[str, Any]]:
    """Registry records for the Phase 2 baselines, read from their saved reports."""
    out = []
    specs = [
        (
            "baseline_logistic_v1",
            "reports/phase2_superseded_v1/evaluation_metrics.json",
            "v1: included TermInMonths (outcome leakage, found in Stage 3) and "
            "CollateralInd, BusinessAge (era-coded). Metrics not comparable.",
        ),
        (
            "baseline_logistic_v2",
            "reports/phase2/evaluation_metrics.json",
            "v2: era-coded features removed but still included TermInMonths "
            "(outcome leakage). Uncalibrated. Metrics not comparable.",
        ),
    ]
    for rid, rel, note in specs:
        path = root / rel
        if not path.exists():
            continue
        d = json.loads(path.read_text(encoding="utf-8"))
        win = {w: d["windows"][w]["metrics"] for w in ("validation", "test", "stress")}
        out.append(
            {
                "id": rid,
                "family": "logistic",
                "status": "superseded",
                "training_window": [1991, 2008],
                "features": "see reports",
                "params": d["selected_model"],
                "calibration": "none",
                "validation": win["validation"],
                "test_exploratory": win["test"],
                "stress": win["stress"],
                "notes": note,
            }
        )
    return out


def run(
    root: Path, cfg_path: Path, *, replicates: int | None = None, log=print
) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    exp = cfg["experiment"]
    seed, n_jobs = exp["seed"], exp["n_jobs"]
    reps = cfg["bootstrap"]["replicates"] if replicates is None else replicates
    out_dir = root / exp["reports"]
    model_dir = root / exp["models"]
    out_dir.mkdir(parents=True, exist_ok=True)
    schema = schema_from_config(cfg["features"])

    df = load_sample(root / exp["sample"])
    masks = split_masks(df, windows_from_spec(load_spec(root / exp["spec"])))

    # 0. Leakage screen on the primary training window (stops the run if flagged)
    primary = cfg["training_windows"]["primary"]
    screen_train = df[training_mask(df, masks["development"], primary)]
    screen = leakage.screen(
        screen_train, df[masks["validation"]], cfg["features"], seed=seed, n_jobs=n_jobs
    )
    excluded = leakage.screen(
        screen_train,
        df[masks["validation"]],
        {"numeric": ["TermInMonths"], "log_numeric": [], "categorical": []},
        seed=seed,
        n_jobs=n_jobs,
    ).assign(note="excluded: outcome leakage")
    pd.concat([screen.assign(note="primary feature"), excluded]).to_csv(
        out_dir / "leakage_screen.csv", index=False
    )
    leakage.term_roundness_by_outcome(df).to_csv(
        out_dir / "term_roundness_by_outcome.csv", index=False
    )
    leakage.enforce(screen, cfg["leakage"]["single_feature_auc_limit"])
    log("leakage screen passed:\n" + screen.to_string(index=False))

    # 1-2. Candidates and finalists
    cands, models = fit_candidates(df, masks, cfg, schema, seed, n_jobs, log)
    cands.to_csv(out_dir / "candidates.csv", index=False)
    finalists = cands.loc[cands.groupby(["family", "window"])["val_log_loss"].idxmin()]

    # 3-4. Calibration selection on validation, champion choice
    val = df[masks["validation"]]
    y_val, groups = val["y"].to_numpy(), val["ApprovalFY"].to_numpy()
    results: dict[str, Any] = {}
    for _, row in finalists.iterrows():
        mid = f"{row['family']}_{row['window']}"
        model = models[row["candidate"]]
        sel = select_calibration(
            model.predict_proba(val), y_val, groups, cfg["calibration"]["methods"]
        )
        results[mid] = {"row": row, "model": model, "calibration": sel}
        log(f"{mid}: calibration {sel['chosen']} oof {sel['oof_log_loss']}")
    champion = min(
        results,
        key=lambda k: results[k]["calibration"]["oof_log_loss"][
            results[k]["calibration"]["chosen"]
        ],
    )
    log(f"champion: {champion}")

    # 5. Evaluation
    summary, years, segs, rels = {}, [], [], []
    for mid, res in results.items():
        model, sel, row = res["model"], res["calibration"], res["row"]
        window_bounds = cfg["training_windows"][row["window"]]
        train = df[training_mask(df, masks["development"], window_bounds)]
        ev, preds, thr = evaluate_model(
            df, masks, model, sel, replicates=reps, seed=cfg["bootstrap"]["seed"]
        )
        years.append(per_year(df, masks, preds, mid))
        for w, (_, calp) in preds.items():
            r = reliability_table(df.loc[masks[w], "y"].to_numpy(), calp)
            r.insert(0, "window", w)
            r.insert(0, "model", mid)
            rels.append(r)
        if mid == champion:
            segs.append(segments(df, masks, preds, train, mid))
            score_drift, feature_drift = drift(df, masks, model, train, schema)
            score_drift.to_csv(out_dir / "drift_score.csv", index=False)
            feature_drift.to_csv(out_dir / "drift_features.csv", index=False)
            explanations(df, masks, model, train, seed).to_csv(
                out_dir / "explanations_global.csv", index=False
            )
        summary[mid] = {
            "family": row["family"],
            "training_window": window_bounds,
            "params": model.params,
            "training_rows": int(row["training_rows"]),
            "training_rate": float(row["training_rate"]),
            "calibration": sel["chosen"],
            "calibration_oof_log_loss": sel["oof_log_loss"],
            "calibrator_params": sel["calibrator"].params_,
            "threshold_validation_youden": thr,
            "windows": ev,
        }
        status = "champion" if mid == champion else "challenger"
        meta = artifacts.save(
            {"model": model, "calibrator": sel["calibrator"]},
            model_dir / f"{mid}.joblib",
            {
                "id": mid,
                "status": status,
                "features": cfg["features"],
                **{k: v for k, v in summary[mid].items() if k != "windows"},
                "sample_sha256": artifacts.sha256_file(root / exp["sample"]),
                "config_sha256": artifacts.sha256_file(cfg_path),
            },
        )
        registry.upsert(
            root / exp["registry"],
            {
                "id": mid,
                "family": row["family"],
                "status": status,
                "training_window": window_bounds,
                "features": cfg["features"],
                "params": model.params,
                "calibration": sel["chosen"],
                "validation": ev["validation"]["calibrated"],
                "validation_raw": ev["validation"]["raw"],
                "test_exploratory": ev["test"]["calibrated"],
                "stress": ev["stress"]["calibrated"],
                "artifact": f"{exp['models']}/{mid}.joblib",
                "artifact_sha256": meta["artifact_sha256"],
                "notes": "validation metrics: leave-one-year-out calibrated",
            },
        )
        log(f"{mid}: evaluated")

    pd.concat(years).to_csv(out_dir / "by_year.csv", index=False)
    pd.concat(segs).to_csv(out_dir / "segments.csv", index=False)
    pd.concat(rels).to_csv(out_dir / "reliability.csv", index=False)

    # Ablation and NAICS sensitivity for the champion's family, params and window
    champ = results[champion]
    ab = ablation(
        df,
        masks,
        cfg,
        champ["row"]["family"],
        {
            **champ["model"].params,
            **({"n_jobs": n_jobs} if champ["row"]["family"] == "lightgbm" else {}),
        },
        cfg["training_windows"][champ["row"]["window"]],
        seed,
        champ["calibration"]["chosen"],
    )
    ab.to_csv(out_dir / "ablation.csv", index=False)

    for rec in legacy_records(root):
        registry.upsert(root / exp["registry"], rec)

    payload = {"champion": champion, "models": summary}
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    return payload


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/experiments.toml")
    ap.add_argument(
        "--bootstrap", type=int, default=None, help="override replicate count"
    )
    ap.add_argument(
        "--ablation-only", action="store_true", help="re-run only the ablation"
    )
    args = ap.parse_args()
    root = Path(".")
    if args.ablation_only:
        print(run_ablation(root, root / args.config).to_string(index=False))
        return 0
    result = run(
        root,
        root / args.config,
        replicates=args.bootstrap,
        log=lambda m: print(m, flush=True),
    )
    print("champion:", result["champion"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
