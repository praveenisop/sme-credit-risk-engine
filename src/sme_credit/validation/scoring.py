"""Rescore stored models on the modelling sample (inference only, no refitting).

For each model: raw PD, and calibrated PD under the Stage 3 protocol:
- validation: out-of-fold by approval year with the model's chosen method;
- test and stress: the calibrator fitted on all of validation (stored in the artifact).

``reproduction_check`` compares the rescored calibrated metrics with the stored
Stage 3 results; validation must not proceed if they disagree.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.modelling import artifacts
from sme_credit.modelling.calibration import out_of_fold
from sme_credit.modelling.evaluation import metrics

WINDOWS = ("validation", "test", "stress")


def stage3_models(root: Path) -> dict[str, dict]:
    """Finalists from results.json plus the v1 Bayesian challenger."""
    res = json.loads((root / "reports/phase3/results.json").read_text("utf-8"))
    out = {
        mid: {
            "artifact": root / "models/phase3" / f"{mid}.joblib",
            "calibration": m["calibration"],
            "stored": {w: m["windows"][w]["calibrated"] for w in WINDOWS},
            "champion": mid == res["champion"],
        }
        for mid, m in res["models"].items()
    }
    bayes = root / "reports/phase3/bayes/summary.json"
    if bayes.exists():
        b = json.loads(bayes.read_text("utf-8"))
        out["bayes_hierarchical_primary"] = {
            "artifact": root / "models/phase3/bayes_hierarchical_primary.joblib",
            "calibration": b["calibration"],
            "stored": b["windows_calibrated"],
            "champion": False,
        }
    return out


def score(payload: dict, method: str, df: pd.DataFrame, masks: dict) -> pd.DataFrame:
    model, cal = payload["model"], payload["calibrator"]
    parts = []
    for w in WINDOWS:
        sub = df[masks[w]]
        raw = np.asarray(model.predict_proba(sub), dtype=float)
        if w == "validation":
            calp = out_of_fold(
                raw, sub["y"].to_numpy(), sub["ApprovalFY"].to_numpy(), method
            )
        else:
            calp = cal.transform(raw)
        parts.append(
            pd.DataFrame({"row": np.flatnonzero(masks[w]), "raw": raw, "cal": calp})
        )
    return pd.concat(parts).set_index("row").sort_index()


def score_all(root: Path, df: pd.DataFrame, masks: dict, models: dict) -> pd.DataFrame:
    """Wide frame indexed like df (out-of-time rows): raw_<id>, cal_<id>."""
    cols = {}
    for mid, info in models.items():
        payload, _ = artifacts.load(info["artifact"])
        s = score(payload, info["calibration"], df, masks)
        cols[f"raw_{mid}"] = s["raw"]
        cols[f"cal_{mid}"] = s["cal"]
    return pd.DataFrame(cols)


def reproduction_check(
    df: pd.DataFrame, masks: dict, scores: pd.DataFrame, models: dict, tol: float = 1e-9
) -> pd.DataFrame:
    rows = []
    for mid, info in models.items():
        for w in WINDOWS:
            idx = np.flatnonzero(masks[w])
            m = metrics(
                df["y"].to_numpy()[idx], scores.loc[idx, f"cal_{mid}"].to_numpy()
            )
            for k in ("log_loss", "roc_auc", "brier", "mean_predicted"):
                stored = info["stored"][w][k]
                rows.append(
                    {
                        "model": mid,
                        "window": w,
                        "metric": k,
                        "stored": stored,
                        "rescored": m[k],
                        "abs_diff": abs(m[k] - stored),
                        "match": abs(m[k] - stored) <= tol,
                    }
                )
    return pd.DataFrame(rows)
