"""Apply the risk engine to the champion PD model (aggregate outputs only).

    uv run --locked python -m sme_credit.risk.run

Outputs in reports/phase4/:
- el_backtest_by_cohort.csv: expected loss rate (gross view, CCF 1, measured
  severity proxy) against the realised charge-off proxy rate per approval year.
- scenarios.csv, sensitivity_grid.csv: lender-view EL under the configured stresses.
- decision_analysis.csv: approve/decline under the configured economics, with
  observed outcomes of approved and declined loans (validation decides nothing
  here; the rule is fixed by the economics config, not fitted).
- summary.json.
Test rows are labelled exploratory (see the registry's test protocol).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts
from sme_credit.risk import engine

WINDOWS = ["validation", "test", "stress"]


def champion_path(root: Path) -> tuple[str, Path]:
    results = json.loads(
        (root / "reports/phase3/results.json").read_text(encoding="utf-8")
    )
    cid = results["champion"]
    return cid, root / "models/phase3" / f"{cid}.joblib"


def score(payload: dict, df: pd.DataFrame) -> np.ndarray:
    return payload["calibrator"].transform(payload["model"].predict_proba(df))


def run(root: Path) -> dict:
    cid, path = champion_path(root)
    payload, meta = artifacts.load(path)
    a, econ, scenarios = engine.load_config(root / "configs/risk.toml", root=root)
    gross_a = engine.Assumptions(**{**a.__dict__, "view": "gross"})

    df = load_sample(root / "data/processed/sba_7a_modelling_sample.csv.gz")
    masks = split_masks(
        df, windows_from_spec(load_spec(root / "configs/modelling.toml"))
    )
    deid = pd.read_csv(
        root / "data/interim/sba_7a_deidentified.csv.gz",
        usecols=["source_file", "source_row", "GrossChargeOffAmount"],
        low_memory=False,
    )
    out = root / "reports/phase4"
    out.mkdir(parents=True, exist_ok=True)

    backtest, scen_rows, decisions = [], [], []
    grid = None
    for w in WINDOWS:
        part = df[masks[w]].merge(
            deid, on=["source_file", "source_row"], how="left", validate="one_to_one"
        )
        pd_ = score(payload, part)
        approved = part["GrossApproval"].to_numpy()
        guaranteed = part["SBAGuaranteedApproval"].to_numpy()
        y = part["y"].to_numpy()
        realised = np.where(y == 1, part["GrossChargeOffAmount"].to_numpy(), 0.0)

        ead = engine.exposure_at_default(approved, a)
        g = engine.guarantee_share(approved, guaranteed)
        el_gross = engine.expected_loss(pd_, engine.loss_given_default(g, gross_a), ead)
        lgd_lender = engine.loss_given_default(g, a)
        el_lender = engine.expected_loss(pd_, lgd_lender, ead)

        frame = pd.DataFrame(
            {
                "fy": part["ApprovalFY"].to_numpy(),
                "y": y,
                "pd": pd_,
                "ead": ead,
                "el_gross": el_gross,
                "el_lender": el_lender,
                "realised": realised,
            }
        )
        for fy, c in frame.groupby("fy"):
            backtest.append(
                {
                    "window": w,
                    "ApprovalFY": int(fy),
                    "loans": len(c),
                    "mean_pd": float(c["pd"].mean()),
                    "observed_default_rate": float(c["y"].mean()),
                    "expected_loss_rate_gross": float(
                        c["el_gross"].sum() / c["ead"].sum()
                    ),
                    "expected_loss_rate_lender": float(
                        c["el_lender"].sum() / c["ead"].sum()
                    ),
                    "realised_loss_rate_proxy": float(
                        c["realised"].sum() / c["ead"].sum()
                    ),
                }
            )

        t = engine.scenario_table(pd_, approved, guaranteed, a, scenarios)
        t.insert(0, "window", w)
        scen_rows.append(t)
        if w == "validation":
            grid = engine.sensitivity_grid(
                pd_,
                approved,
                guaranteed,
                a,
                [-1.0, -0.5, 0.0, 0.5, 1.0],
                [-0.1, 0.0, 0.1, 0.2],
            )

        profit = engine.expected_profit(pd_, lgd_lender, ead, econ)
        approve = profit["expected_profit"].to_numpy() > econ.hurdle
        star = engine.breakeven_pd(lgd_lender, ead, econ)
        # Simulated realised profit: assumptions applied to OBSERVED outcomes.
        years_obs = econ.expected_life_years * np.where(
            y == 1, econ.default_timing, 1.0
        )
        carry_obs = engine.net_carry_per_year(ead, econ) * years_obs
        lender_loss_obs = realised * (1 - g * a.guarantee_honoured)
        sim_profit = carry_obs - lender_loss_obs - econ.origination_cost
        for label, m in (("approved", approve), ("declined", ~approve)):
            n = int(m.sum())
            decisions.append(
                {
                    "window": w,
                    "group": label,
                    "loans": n,
                    "share": n / len(m),
                    "mean_pd": float(pd_[m].mean()) if n else np.nan,
                    "observed_default_rate": float(y[m].mean()) if n else np.nan,
                    "expected_profit_total": float(
                        profit["expected_profit"].to_numpy()[m].sum()
                    ),
                    "simulated_realised_profit_total": float(sim_profit[m].sum()),
                    "median_breakeven_pd": float(np.median(star[m])) if n else np.nan,
                }
            )

    pd.DataFrame(backtest).to_csv(out / "el_backtest_by_cohort.csv", index=False)
    pd.concat(scen_rows).to_csv(out / "scenarios.csv", index=False)
    grid.to_csv(out / "sensitivity_grid.csv", index=False)
    pd.DataFrame(decisions).to_csv(out / "decision_analysis.csv", index=False)
    summary = {
        "champion": cid,
        "champion_sha256": meta["artifact_sha256"],
        "lgd_source": a.lgd_source,
        "gross_lgd": a.gross_lgd,
        "view": a.view,
        "ccf": a.ccf,
        "economics": econ.__dict__,
        "note": "All economics are Assumptions. Simulated realised profit applies "
        "them to observed outcomes. "
        "Test rows are exploratory. Not IFRS 9.",
    }
    (out / "summary.json").write_text(
        json.dumps(summary, indent=2, default=float) + "\n", encoding="utf-8"
    )
    return summary


def main() -> int:
    print(json.dumps(run(Path(".")), indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
