"""Monitoring and governance metadata (Phase 5, workstream F).

    uv run --locked python -m sme_credit.monitoring

What a monitoring cycle would compute, replayed on historical approval cohorts:
- leading indicators, available at approval: score PSI and feature PSI versus the
  champion's training population;
- lagging indicators, available only once a cohort's five-year outcome has matured:
  observed / expected default ratio (O/E) and ROC-AUC drop versus validation.
Each indicator gets an alert state (GREEN / AMBER / RED) from configurable thresholds
(configs/hardening.toml [monitoring]) and a recommended action.

Also writes a version record (artefact hashes, data and configuration hashes,
package versions, git commit) so every report can be tied to exact inputs.

Replay caveat: in live use the lagging indicators arrive five years after approval.
Here every cohort is already matured, which a real monitor would not have.
"""

from __future__ import annotations

import datetime as dt
import json
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.baseline.features import schema_from_config
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts
from sme_credit.modelling.evaluation import (
    categorical_psi_seen,
    categorical_tvd,
    score_psi,
)
from sme_credit.validation import stats as vs

GREEN, AMBER, RED, NOT_ASSESSED = "GREEN", "AMBER", "RED", "NOT ASSESSED"
ACTIONS = {
    GREEN: "No action; continue scheduled monitoring.",
    AMBER: "Investigate drivers at the next scheduled review; document the finding.",
    RED: "Escalate to the model owner; consider recalibration on recent matured "
    "cohorts or restricting use; record the decision in the change log.",
    NOT_ASSESSED: "Too few loans to assess; pool with adjacent periods.",
}
RATIONALE = {
    "score_psi": "Population stability of the PD score. 0.10/0.25 are industry "
    "conventions (rule of thumb, not a test).",
    "max_feature_psi": "Largest PSI across input features; same conventions. "
    "Flags input shifts such as new programme codes before outcomes arrive.",
    "oe_ratio": "Observed / expected defaults. A relative miss of 15% (30%) moves "
    "expected loss by the same proportion.",
    "structural_mix_change": "Total-variation distance between a structural feature's "
    "category mix in the cohort and in training: the share of loans whose category "
    "would have to move to reproduce training. Measures programme codes appearing or "
    "disappearing without the PSI floor artefact. Shown separately: not model "
    "deterioration.",
    "structural_unseen": "Share of a cohort's loans in categories never seen in "
    "training. Measures how much of the book is scored from categories the model has "
    "no estimate for.",
    "auc_drop": "Absolute ROC-AUC drop versus the validation window; chosen to "
    "exceed resampling noise.",
}


STRUCTURAL_ACTION = {
    GREEN: "No structural change detected in the monitored categories.",
    AMBER: "Document the change in category mix; confirm the feature definitions "
    "with the data owner. Not a model-deterioration signal by itself.",
    RED: "Structural change in a feature the model uses. Confirm whether new or "
    "withdrawn categories are handled correctly, and check the outcome of the "
    "affected categories before any recalibration decision.",
    NOT_ASSESSED: "No categorical structural feature configured.",
}


def unseen_share(reference: pd.Series, current: pd.Series) -> float:
    """Share of current rows whose category never appears in the reference."""
    seen = set(reference.astype(object).fillna("MISSING").astype(str))
    cur = current.astype(object).fillna("MISSING").astype(str)
    return float((~cur.isin(seen)).mean()) if len(cur) else np.nan


def structural_state(mix: float, unseen: float, m: dict[str, Any]) -> str:
    """Structural alert: the worse of category mix change (TVD) and unseen share.

    Both are reported. The state is derived from them, never fixed.
    """
    if mix is None and unseen is None:
        return NOT_ASSESSED
    parts = [
        state(mix, m["structural_mix_amber"], m["structural_mix_red"]),
        state(unseen, m["unseen_share_amber"], m["unseen_share_red"]),
    ]
    rated = [s for s in parts if s != NOT_ASSESSED]
    return worst(rated) if rated else NOT_ASSESSED


def state(value: float, amber: float, red: float) -> str:
    """Alert state for an indicator where larger values are worse."""
    if value is None or not np.isfinite(value):
        return NOT_ASSESSED
    return RED if value > red else AMBER if value > amber else GREEN


def oe_state(oe: float, amber: float, red: float) -> str:
    if oe is None or not np.isfinite(oe):
        return NOT_ASSESSED
    return state(abs(oe - 1.0), amber, red)


def worst(states: list[str]) -> str:
    order = [GREEN, AMBER, RED]
    rated = [s for s in states if s in order]
    return max(rated, key=order.index) if rated else NOT_ASSESSED


def thresholds_table(m: dict[str, Any]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "indicator": "score_psi",
                "type": "leading",
                "amber": m["psi_amber"],
                "red": m["psi_red"],
                "rule": "PSI > threshold",
                "rationale": RATIONALE["score_psi"],
            },
            {
                "indicator": "max_feature_psi",
                "type": "leading",
                "amber": m["psi_amber"],
                "red": m["psi_red"],
                "rule": "PSI > threshold",
                "rationale": RATIONALE["max_feature_psi"],
            },
            {
                "indicator": "structural_mix_change",
                "type": "structural (data definition)",
                "amber": m["structural_mix_amber"],
                "red": m["structural_mix_red"],
                "rule": "total-variation mix change of a structural feature > "
                "threshold; reported separately, not in the overall state",
                "rationale": RATIONALE["structural_mix_change"],
            },
            {
                "indicator": "structural_unseen_share",
                "type": "structural (data definition)",
                "amber": m["unseen_share_amber"],
                "red": m["unseen_share_red"],
                "rule": "share of cohort loans in categories unseen in training > "
                "threshold",
                "rationale": RATIONALE["structural_unseen"],
            },
            {
                "indicator": "oe_ratio",
                "type": "lagging (5-year outcome)",
                "amber": m["oe_amber"],
                "red": m["oe_red"],
                "rule": "|O/E - 1| > threshold",
                "rationale": RATIONALE["oe_ratio"],
            },
            {
                "indicator": "auc_drop",
                "type": "lagging (5-year outcome)",
                "amber": m["auc_drop_amber"],
                "red": m["auc_drop_red"],
                "rule": "validation AUC - cohort AUC > threshold",
                "rationale": RATIONALE["auc_drop"],
            },
        ]
    )


def cohort_monitoring(
    df: pd.DataFrame,
    p: np.ndarray,
    raw: np.ndarray,
    p_train: np.ndarray,
    train: pd.DataFrame,
    schema,
    auc_reference: float,
    m: dict[str, Any],
) -> pd.DataFrame:
    """One row per approval cohort: indicators, states, overall state and action.

    Score PSI compares raw scores with the raw training scores (training rows have
    no out-of-sample calibrated score); O/E and ROC-AUC use the calibrated PD ``p``.
    """
    rows = []
    for fy, idx in df.groupby("ApprovalFY").indices.items():
        sub = df.iloc[idx]
        pp = p[idx]
        y = sub["y"].to_numpy().astype(float)
        n = len(sub)
        feat = {
            c: score_psi(train[c].to_numpy(), sub[c].to_numpy()) for c in schema.numeric
        }
        feat |= {c: categorical_psi_seen(train[c], sub[c]) for c in schema.categorical}
        tvd = {
            c: categorical_tvd(train[c], sub[c])
            for c in m["structural_features"]
            if c in schema.categorical
        }
        # Every feature's PSI is kept in the output. Structural features are separated
        # from predictive features so that a data-definition change does not read as
        # model deterioration.
        structural = [c for c in m["structural_features"] if c in feat]
        predictive = {c: v for c, v in feat.items() if c not in structural}
        top = max(predictive, key=predictive.get)
        unseen = {
            c: unseen_share(train[c], sub[c])
            for c in structural
            if c in schema.categorical
        }
        enough = n >= m["min_loans"]
        if enough:
            fm = vs.full_metrics(y, pp)
            oe, auc = fm["oe_ratio"], fm["roc_auc"]
        else:
            oe = auc = np.nan
        row = {
            "window": sub["window"].iloc[0],
            "ApprovalFY": int(fy),
            "loans": n,
            "score_psi": score_psi(p_train, raw[idx]),
            "max_feature_psi": predictive[top],
            "max_psi_feature": top,
            **{f"psi_{c}": v for c, v in feat.items()},
            **{f"tvd_{c}": v for c, v in tvd.items()},
            "structural_mix_change": max(
                (tvd[c] for c in structural if c in tvd), default=np.nan
            ),
            "structural_feature": ", ".join(structural),
            "structural_unseen_share": max(unseen.values(), default=np.nan),
            "oe_ratio": oe,
            "roc_auc": auc,
            "auc_drop": auc_reference - auc if enough else np.nan,
        }
        row["score_psi_state"] = state(row["score_psi"], m["psi_amber"], m["psi_red"])
        row["feature_psi_state"] = state(
            row["max_feature_psi"], m["psi_amber"], m["psi_red"]
        )
        row["oe_state"] = oe_state(oe, m["oe_amber"], m["oe_red"])
        row["auc_state"] = state(
            row["auc_drop"], m["auc_drop_amber"], m["auc_drop_red"]
        )
        row["structural_state"] = structural_state(
            row["structural_mix_change"], row["structural_unseen_share"], m
        )
        row["structural_action"] = STRUCTURAL_ACTION[row["structural_state"]]
        # Overall state: predictive evidence only (score, predictive
        # features, O/E, AUC). Structural state is excluded by design.
        row["overall_state"] = worst(
            [
                row[k]
                for k in (
                    "score_psi_state",
                    "feature_psi_state",
                    "oe_state",
                    "auc_state",
                )
            ]
        )
        row["action"] = ACTIONS[row["overall_state"]]
        rows.append(row)
    return pd.DataFrame(rows)


def segment_alerts(seg: pd.DataFrame, m: dict[str, Any]) -> pd.DataFrame:
    """O/E alert states for the champion's (non-suppressed) segment calibration rows."""
    out = seg.copy()
    sup = out["suppressed"].astype(bool)
    out["oe_state"] = [
        NOT_ASSESSED if s else oe_state(v, m["oe_amber"], m["oe_red"])
        for s, v in zip(sup, out["oe_ratio"], strict=True)
    ]
    out["action"] = out["oe_state"].map(ACTIONS)
    keep = [
        "window",
        "segment",
        "level",
        "loans",
        "suppressed",
        "observed_rate",
        "mean_pd",
        "oe_ratio",
        "oe_state",
        "action",
    ]
    return out[[c for c in keep if c in out.columns]]


def _git(root: Path, *args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def version_record(root: Path) -> dict[str, Any]:
    """Hashes of every model artefact, the sample, configs, plus environment."""
    models = {}
    for meta in sorted((root / "models").glob("phase*/*.json")):
        info = json.loads(meta.read_text("utf-8"))
        models[str(meta.relative_to(root).with_suffix(".joblib"))] = info.get(
            "artifact_sha256"
        )
    configs = {
        str(p.relative_to(root)): artifacts.sha256_file(p)
        for p in sorted((root / "configs").glob("*.toml"))
    }
    manifest = root / "data/processed/sba_7a_modelling_sample.manifest.json"
    man = json.loads(manifest.read_text("utf-8")) if manifest.exists() else {}
    status = _git(root, "status", "--porcelain")
    return {
        "generated_utc": dt.datetime.now(dt.UTC).replace(microsecond=0).isoformat(),
        "git_commit": _git(root, "rev-parse", "HEAD"),
        "git_branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "git_worktree_clean": None if status is None else status == "",
        "model_artifacts_sha256": models,
        "config_sha256": configs,
        "sample_manifest": {k: man[k] for k in man if "sha256" in k or k in ("rows",)},
        "package_versions": artifacts.versions(),
    }


def run(root: Path) -> dict[str, Any]:
    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    m = hcfg["monitoring"]
    out = root / hcfg["paths"]["reports"] / "monitoring"
    out.mkdir(parents=True, exist_ok=True)
    pred = root / hcfg["paths"]["predictions"]

    res = json.loads((root / "reports/phase3/results.json").read_text("utf-8"))
    champ = res["champion"]
    payload, _ = artifacts.load(root / "models/phase3" / f"{champ}.joblib")
    model = payload["model"]
    schema = schema_from_config(cfg["features"])
    sample = load_sample(root / cfg["experiment"]["sample"])
    masks = split_masks(
        sample, windows_from_spec(load_spec(root / cfg["experiment"]["spec"]))
    )
    lo, hi = res["models"][champ]["training_window"]
    dev = (
        np.asarray(masks["development"])
        & sample["ApprovalFY"].between(lo, hi).to_numpy()
    )
    train = sample[dev]
    p_train = model.predict_proba(train)

    scores = pd.read_pickle(pred / "validation_scores.pkl")
    oot = np.flatnonzero(
        np.asarray(masks["validation"] | masks["test"] | masks["stress"])
    )
    df = sample.iloc[oot].reset_index(drop=True)
    p = scores.loc[oot, f"cal_{champ}"].to_numpy()
    raw = scores.loc[oot, f"raw_{champ}"].to_numpy()
    val = df["window"].eq("validation").to_numpy()
    auc_ref = vs.full_metrics(df["y"].to_numpy()[val].astype(float), p[val])["roc_auc"]

    cohort = cohort_monitoring(df, p, raw, p_train, train, schema, auc_ref, m)
    cohort["evidence"] = "Measured (historical replay; outcomes matured)"
    cohort.to_csv(out / "cohort_monitoring.csv", index=False)

    seg_path = root / hcfg["paths"]["reports"] / "validation/segment_calibration.csv"
    seg = pd.read_csv(seg_path)
    seg = seg[seg["model"] == champ]
    alerts = segment_alerts(seg, m)
    alerts["evidence"] = "Measured"
    alerts.to_csv(out / "segment_alerts.csv", index=False)

    thresholds_table(m).assign(evidence="Assumption (stated thresholds)").to_csv(
        out / "thresholds.csv", index=False
    )
    versions = version_record(root)
    (out / "versions.json").write_text(json.dumps(versions, indent=2) + "\n", "utf-8")

    summary = {
        "champion": champ,
        "auc_reference_validation": auc_ref,
        "cohort_states": cohort["overall_state"].value_counts().to_dict(),
        "structural_states": cohort["structural_state"].value_counts().to_dict(),
        "structural_features": m["structural_features"],
        "segment_states": alerts["oe_state"].value_counts().to_dict(),
        "thresholds": m,
        "replay_caveat": "Lagging indicators use matured five-year outcomes; a live "
        "monitor sees them only five years after approval.",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", "utf-8"
    )
    return summary


def main() -> int:
    print(json.dumps(run(Path(".")), indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
