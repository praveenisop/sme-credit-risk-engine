"""Evaluate the saved baseline on each window, and write the Phase 2 reports.

Reads the frozen sample and the saved artifact. Fits nothing. Uses the threshold stored
in the artifact metadata (set on validation during training).

Development metrics are on training rows and are NOT evidence of generalisation, so they
get no bootstrap interval. Validation, primary test and stress get both bootstraps.

Run: uv run --locked python -m sme_credit.baseline.evaluate
"""

from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import (
    cohort_bootstrap,
    confusion_at,
    discrimination_and_quality,
    reliability_table,
    roc_auc,
    row_bootstrap,
)
from sme_credit.baseline.model import (
    load_artifact,
    predict_proba,
    unseen_category_counts,
)
from sme_credit.baseline.plots import plot_curves, plot_reliability, plot_selection
from sme_credit.baseline.reporting import write_reports
from sme_credit.dataset import (
    WINDOW_ORDER,
    load_sample,
    load_spec,
    split_masks,
    windows_from_spec,
)

BOOTSTRAP_WINDOWS = ("validation", "test", "stress")


def _load_cfg(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def _pct(x: float | None, digits: int = 3) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _num(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _ci(ci: dict[str, dict[str, float]] | None, key: str, digits: int = 4) -> str:
    if ci is None or key not in ci:
        return "not computed"
    return f"[{ci[key]['lo']:.{digits}f}, {ci[key]['hi']:.{digits}f}]"


def evaluate(cfg_path: Path, root: Path) -> dict[str, Any]:
    cfg = _load_cfg(cfg_path)
    schema = schema_from_config(cfg["features"])
    spec_toml = load_spec(root / cfg["experiment"]["spec"])
    windows = windows_from_spec(spec_toml)
    pipe, loaded_schema, meta = load_artifact(root / cfg["paths"]["model"])
    if loaded_schema != schema:
        raise RuntimeError("artifact schema differs from configs/baseline.toml")
    threshold = float(meta["threshold"]["threshold"])

    df = load_sample(root / cfg["experiment"]["sample"])
    masks = split_masks(df, windows)
    reps = int(cfg["bootstrap"]["replicates"])
    seed = int(cfg["bootstrap"]["seed"])

    results: dict[str, Any] = {}
    prediction_parts = []
    cohort_rows = []
    rel_tables: dict[str, pd.DataFrame] = {}
    curves: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for w in WINDOW_ORDER:
        d = df[masks[w]]
        y = d["y"].to_numpy(dtype=int)
        p = predict_proba(pipe, schema, d)
        metrics = discrimination_and_quality(y, p)
        boot_row = boot_coh = None
        if w in BOOTSTRAP_WINDOWS:
            boot_row = row_bootstrap(y, p, replicates=reps, seed=seed)
            boot_coh = cohort_bootstrap(
                y, p, d["ApprovalFY"].to_numpy(), replicates=reps, seed=seed
            )
        rel = reliability_table(y, p)
        rel_tables[w] = rel
        curves[w] = (y, p)
        results[w] = {
            "metrics": metrics,
            "confusion_at_validation_threshold": confusion_at(y, p, threshold),
            "bootstrap_row": boot_row,
            "bootstrap_cohort": boot_coh,
            "reliability": rel.to_dict(orient="records"),
            "unseen_categories": unseen_category_counts(pipe, schema, d),
            "roc_points": int(len(roc_curve(y, p)[0])),
            "pr_points": int(len(precision_recall_curve(y, p)[0])),
        }
        for fy, g in d.assign(p_hat=p).groupby("ApprovalFY", observed=True):
            gy = g["y"].to_numpy(dtype=int)
            gp = g["p_hat"].to_numpy(dtype=float)
            auc = roc_auc(gy, gp) if 0 < gy.sum() < len(gy) else None
            cohort_rows.append(
                {
                    "window": w,
                    "ApprovalFY": str(fy),
                    "rows": int(len(gy)),
                    "defaults": int(gy.sum()),
                    "observed_rate": float(gy.mean()),
                    "mean_predicted": float(gp.mean()),
                    "roc_auc": auc,
                }
            )
        prediction_parts.append(
            pd.DataFrame(
                {
                    "source_file": d["source_file"].to_numpy(),
                    "source_row": d["source_row"].to_numpy(),
                    "ApprovalFY": d["ApprovalFY"].to_numpy(),
                    "window": w,
                    "y": y,
                    "p_hat": p,
                    "model": meta["experiment"],
                }
            )
        )

    predictions = pd.concat(prediction_parts, ignore_index=True)
    pred_path = root / cfg["paths"]["predictions"]
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        pred_path, index=False, compression={"method": "gzip", "mtime": 0}
    )

    coef = pipe.named_steps["model"].coef_.ravel()
    names = meta["feature_names_out"]
    coefficients = pd.DataFrame(
        {
            "feature": names,
            "coefficient": coef,
            "odds_ratio": np.exp(coef),
        }
    )
    coefficients["abs"] = coefficients["coefficient"].abs()
    coefficients = coefficients.sort_values("abs", ascending=False).drop(columns="abs")

    out_dir = root / cfg["paths"]["reports"]
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": meta["experiment"],
        "selected_model": meta["selected_model"],
        "threshold": meta["threshold"],
        "windows": results,
        "cohorts": cohort_rows,
        "coefficients_top": coefficients.head(25).to_dict(orient="records"),
        "intercept": float(pipe.named_steps["model"].intercept_[0]),
    }
    (out_dir / "evaluation_metrics.json").write_text(
        json.dumps(payload, indent=2, default=float) + "\n", encoding="utf-8"
    )
    coefficients.to_csv(out_dir / "coefficients.csv", index=False)
    pd.DataFrame(cohort_rows).to_csv(out_dir / "cohort_metrics.csv", index=False)

    fig_dir = out_dir / "figures"
    plot_reliability(rel_tables, fig_dir / "reliability_diagrams.png")
    plot_curves(curves, fig_dir / "roc_and_pr_curves.png")
    comparison = pd.read_csv(out_dir / "model_comparison.csv")
    plot_selection(comparison, fig_dir / "validation_selection.png")

    write_reports(
        out_dir=out_dir,
        meta={**meta, "intercept": payload["intercept"]},
        results=results,
        cohorts=pd.DataFrame(cohort_rows),
        coefficients=coefficients,
        comparison=comparison,
        threshold=threshold,
        replicates=reps,
    )
    return payload


def main() -> int:
    from sme_credit.config import load_config as load_base_config

    base = load_base_config()
    payload = evaluate(base.paths.root / "configs" / "baseline.toml", base.paths.root)
    for w in WINDOW_ORDER:
        m = payload["windows"][w]["metrics"]
        print(
            f"{w:12s} n={m['n']:>8,} rate={_pct(m['default_rate'])} "
            f"AUC={_num(m['roc_auc'])} PR-AUC={_num(m['pr_auc'])} "
            f"logloss={_num(m['log_loss'])} Brier={_num(m['brier'])}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
