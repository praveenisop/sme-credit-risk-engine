"""Data access for the Streamlit app (testable without Streamlit).

The app only reads the bundle in app/assets/ (built by ``sme_credit.app_bundle``).
Every file's SHA-256 is checked against the bundle manifest before use, and model
artifacts go through the version-checked loader.
"""

from __future__ import annotations

import json
import logging
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sme_credit.modelling import artifacts
from sme_credit.risk import engine

log = logging.getLogger("sme_credit.app")

ILLUSTRATIVE = (
    "Illustrative synthetic input: not a real borrower and not an SBA record."
)


class BundleError(RuntimeError):
    pass


class Bundle:
    def __init__(self, path: Path):
        self.path = Path(path)
        manifest_path = self.path / "manifest.json"
        if not manifest_path.exists():
            raise BundleError(
                f"no app bundle at {self.path}; run `python -m sme_credit.app_bundle`"
            )
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        bad = [
            f
            for f, h in self.manifest["files"].items()
            if artifacts.sha256_file(self.path / f) != h
        ]
        if bad:
            raise BundleError(f"bundle files changed since they were built: {bad}")
        log.info(
            "bundle verified: %d files, champion %s",
            len(self.manifest["files"]),
            self.champion_id,
        )

    @property
    def champion_id(self) -> str:
        return self.manifest["champion"]

    def has(self, rel: str) -> bool:
        return rel in self.manifest["files"]

    def table(self, rel: str) -> pd.DataFrame:
        return pd.read_csv(self.path / rel)

    def json(self, rel: str) -> Any:
        return json.loads((self.path / rel).read_text(encoding="utf-8"))

    @cached_property
    def champion(self) -> tuple[dict, dict]:
        return artifacts.load(self.path / f"{self.champion_id}.joblib")

    @cached_property
    def bayes(self) -> tuple[dict, dict] | None:
        name = "bayes_hierarchical_primary.joblib"
        return artifacts.load(self.path / name) if self.has(name) else None

    @cached_property
    def risk(self):
        return engine.load_config(self.path / "configs/risk.toml", root=self.path)


def option_lists(model) -> dict[str, list[str]]:
    """Category levels the model saw in training (the only valid dropdown values)."""
    if hasattr(model, "categories_") and model.categories_:
        return {c: list(v) for c, v in model.categories_.items()}
    enc = model.pipeline_.named_steps["preprocess"].named_transformers_["categorical"]
    cats = enc.named_steps["onehot"].categories_
    return {
        c: [str(x) for x in levels]
        for c, levels in zip(model.schema.categorical, cats, strict=True)
    }


def borrower_frame(inputs: dict[str, Any], model) -> pd.DataFrame:
    """One-row frame with exactly the model's columns; missing inputs are rejected."""
    missing = [c for c in model.schema.columns if c not in inputs]
    if missing:
        raise ValueError(f"missing inputs: {missing}")
    row = {c: inputs[c] for c in model.schema.columns}
    for c in model.schema.numeric:
        value = float(row[c])
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{c} must be a non-negative number")
        row[c] = value
    if row.get("SBAGuaranteedApproval", 0) > row.get("GrossApproval", np.inf):
        raise ValueError("guaranteed amount cannot exceed the approved amount")
    return pd.DataFrame([row])


def explain_one(payload: dict, frame: pd.DataFrame) -> dict[str, Any]:
    model, cal = payload["model"], payload["calibrator"]
    raw = float(model.predict_proba(frame)[0])
    contrib = model.contributions(frame).iloc[0]
    base = float(contrib.pop("base"))
    order = contrib.reindex(contrib.abs().sort_values(ascending=False).index)
    return {
        "pd_raw": raw,
        "pd_calibrated": float(cal.transform(np.array([raw]))[0]),
        "base_log_odds": base,
        "contributions": order,
    }


def bayes_interval(
    payload: dict, inputs: dict[str, Any], level: float = 0.9
) -> dict[str, float]:
    post, cal = payload["model"], payload["calibrator"]
    cols = [
        "GrossApproval",
        "SBAGuaranteedApproval",
        "BusinessType",
        "RevolverStatus",
        "FranchiseStatus",
        "ProcessingMethod",
        "BorrState",
    ]
    frame = pd.DataFrame([{c: inputs[c] for c in cols}])
    draws = cal.transform(post.draws(frame)[:, 0])
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {
        "mean": float(draws.mean()),
        "lo": float(lo),
        "hi": float(hi),
        "level": level,
    }
