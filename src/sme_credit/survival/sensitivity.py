"""Training-window sensitivity of the competing-risks model (Phase 5).

    uv run --locked python -m sme_credit.survival.sensitivity

Question (Hypothesis before this run): does the 2005 paid-in-full batch recording,
which affects about 40% of repaid loans in the FY1991-2008 training window, degrade
the model's ranking of five-year default? Test: refit the same model on approval
years whose repayment dates are almost unaffected (FY2005-2008) and compare
out-of-time ROC-AUC of the raw cumulative PD at each horizon. ROC-AUC needs no
calibration, so the comparison does not depend on the calibrator.

This does not replace the registered challenger (trained FY1991-2008 like the
champion); it is reported beside it. Output:
reports/phase5/survival/training_window_sensitivity.csv
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.baseline.features import schema_from_config
from sme_credit.baseline.metrics import roc_auc
from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.labels import PIF_BATCH_DATES
from sme_credit.survival.events import DEFAULT, event_history, person_period
from sme_credit.survival.model import HazardModel
from sme_credit.validation import loan_dates

TRAINING = {"FY1991-2008 (registered)": (1991, 2008), "FY2005-2008": (2005, 2008)}
WINDOWS = ("validation", "test", "stress")


def run(root: Path) -> pd.DataFrame:
    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    scfg = hcfg["survival"]
    max_years, horizons = scfg["max_years"], list(scfg["horizons"])
    sample = load_sample(root / cfg["experiment"]["sample"])
    spec = windows_from_spec(load_spec(root / cfg["experiment"]["spec"]))
    masks = {k: np.asarray(v) for k, v in split_masks(sample, spec).items()}
    pred = root / hcfg["paths"]["predictions"]
    df = loan_dates.load(root, sample, cache=pred / "loan_dates.pkl")
    hist = event_history(df, max_years)
    batch = df["PaidInFullDate"].isin(pd.to_datetime(PIF_BATCH_DATES)).to_numpy()
    schema = schema_from_config(cfg["features"])

    rows = []
    for name, (lo, hi) in TRAINING.items():
        train = masks["development"] & df["ApprovalFY"].between(lo, hi).to_numpy()
        pif = train & df["LoanStatus"].eq("PIF").to_numpy()
        model = HazardModel(schema, max_years, alpha=scfg["alpha"], seed=42).fit(
            df[train].reset_index(drop=True),
            person_period(hist[train].reset_index(drop=True)),
        )
        for w in WINDOWS:
            m = masks[w]
            h = hist[m]
            valid = h["valid"].to_numpy()
            fd, _ = model.cumulative_incidence(df[m])
            for hz in horizons:
                y = (h["event"].to_numpy() == DEFAULT) & (h["time"].to_numpy() <= hz)
                rows.append(
                    {
                        "training": name,
                        "training_loans": int(train.sum()),
                        "training_pif_batch_share": float(batch[pif].mean()),
                        "converged": model.converged,
                        "window": w,
                        "horizon_years": hz,
                        "roc_auc_raw": roc_auc(y[valid].astype(int), fd[valid, hz - 1]),
                    }
                )
    out = pd.DataFrame(rows)
    out["evidence"] = "Measured (sensitivity; not the registered challenger)"
    out.to_csv(
        root / hcfg["paths"]["reports"] / "survival/training_window_sensitivity.csv",
        index=False,
    )
    return out


def main() -> int:
    out = run(Path("."))
    print(
        out.pivot_table(
            index=["window", "horizon_years"], columns="training", values="roc_auc_raw"
        )
        .round(4)
        .to_string()
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
