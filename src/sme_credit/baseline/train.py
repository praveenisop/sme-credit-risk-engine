"""Train the baseline grid, select on validation, save the chosen model.

No test or stress rows are read here.

Steps:
1. Load the frozen sample; split by window (development / validation / test / stress).
2. Fit each grid candidate on DEVELOPMENT rows only.
3. Score VALIDATION rows. Select the candidate with the lowest validation log loss.
4. Set the decision threshold on VALIDATION (Youden's J) for the selected candidate.
5. Save the selected pipeline and its metadata. Test and stress rows are not read here.

Run: uv run --locked python -m sme_credit.baseline.train
"""

from __future__ import annotations

import json
import sys
import time
import tomllib
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import discrimination_and_quality, youden_threshold
from sme_credit.baseline.model import (
    ModelSpec,
    build_pipeline,
    fit_pipeline,
    predict_proba,
    save_artifact,
    sha256_file,
    unseen_category_counts,
)
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec


def load_config(path: Path) -> dict[str, Any]:
    with path.open("rb") as fh:
        return tomllib.load(fh)


def model_grid(grid: dict[str, Any]) -> list[ModelSpec]:
    return [
        ModelSpec(alpha=float(a), class_weight=str(cw))
        for a in grid["alpha"]
        for cw in grid["class_weight"]
    ]


def fit_candidate(
    spec: ModelSpec, cfg: dict[str, Any], df_dev: pd.DataFrame, schema
) -> tuple[Any, dict[str, Any]]:
    pipe = build_pipeline(
        schema,
        spec,
        seed=cfg["experiment"]["seed"],
        max_iter=cfg["experiment"]["max_iter"],
    )
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        fit_pipeline(pipe, schema, df_dev, df_dev["y"].to_numpy())
    converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
    info = {
        "fit_seconds": round(time.perf_counter() - start, 2),
        "converged": bool(converged),
        "iterations": int(np.max(pipe.named_steps["model"].n_iter_)),
    }
    return pipe, info


def run(cfg_path: Path, root: Path) -> dict[str, Any]:
    cfg = load_config(cfg_path)
    spec_toml = load_spec(root / cfg["experiment"]["spec"])
    windows = windows_from_spec(spec_toml)
    schema = schema_from_config(cfg["features"])
    sample_path = root / cfg["experiment"]["sample"]
    df = load_sample(sample_path)
    masks = split_masks(df, windows)
    dev = df[masks["development"]]
    val = df[masks["validation"]]
    if len(dev) == 0 or len(val) == 0:
        raise RuntimeError("development or validation window is empty")

    candidates = []
    fitted: dict[str, Any] = {}
    for mspec in model_grid(cfg["grid"]):
        pipe, info = fit_candidate(mspec, cfg, dev, schema)
        p_val = predict_proba(pipe, schema, val)
        p_dev = predict_proba(pipe, schema, dev)
        row = {
            "model": mspec.name,
            **mspec.to_dict(),
            **{
                f"dev_{k}": v
                for k, v in discrimination_and_quality(
                    dev["y"].to_numpy(), p_dev
                ).items()
            },
            **{
                f"val_{k}": v
                for k, v in discrimination_and_quality(
                    val["y"].to_numpy(), p_val
                ).items()
            },
            **info,
        }
        candidates.append(row)
        fitted[mspec.name] = (mspec, pipe)

    best_row = min(candidates, key=lambda r: r["val_log_loss"])
    best_spec, best_pipe = fitted[best_row["model"]]
    p_val = predict_proba(best_pipe, schema, val)
    thr = youden_threshold(val["y"].to_numpy(), p_val)

    artifact = root / cfg["paths"]["model"]
    metadata = {
        "experiment": cfg["experiment"]["name"],
        "selected_model": best_spec.to_dict(),
        "selection_criterion": cfg["selection"]["criterion"],
        "threshold": thr,
        "threshold_rule": cfg["selection"]["threshold_rule"],
        "features": schema.to_dict(),
        "feature_names_out": [
            str(n) for n in best_pipe.named_steps["preprocess"].get_feature_names_out()
        ],
        "training_window": list(windows["development"]),
        "validation_window": list(windows["validation"]),
        "training_rows": int(len(dev)),
        "training_defaults": int(dev["y"].sum()),
        "seed": cfg["experiment"]["seed"],
        "sample_sha256": sha256_file(sample_path),
        "manifest_sha256": sha256_file(root / cfg["experiment"]["manifest"]),
        "spec_sha256": sha256_file(root / cfg["experiment"]["spec"]),
        "config_sha256": sha256_file(cfg_path),
        "python_numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
        "unseen_categories_validation": unseen_category_counts(best_pipe, schema, val),
        "fit": {
            "fit_seconds": best_row["fit_seconds"],
            "converged": best_row["converged"],
            "iterations": best_row["iterations"],
        },
    }
    save_artifact(best_pipe, schema, artifact, metadata)

    out_dir = root / cfg["paths"]["reports"]
    out_dir.mkdir(parents=True, exist_ok=True)
    comparison = pd.DataFrame(candidates)
    comparison.to_csv(out_dir / "model_comparison.csv", index=False)
    (out_dir / "model_comparison.json").write_text(
        json.dumps(
            {"selected": best_row["model"], "threshold": thr, "candidates": candidates},
            indent=2,
            default=float,
        )
        + "\n",
        encoding="utf-8",
    )
    return {"selected": best_row["model"], "threshold": thr, "candidates": candidates}


def main() -> int:
    from sme_credit.config import load_config as load_base_config

    base = load_base_config()
    root = base.paths.root
    result = run(root / "configs" / "baseline.toml", root)
    print(f"selected: {result['selected']}")
    print(f"threshold (validation Youden J): {result['threshold']['threshold']:.6f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
