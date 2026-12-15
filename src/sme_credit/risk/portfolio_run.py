"""Portfolio credit-loss and economics study (Phase 5, workstream E).

    uv run --locked python -m sme_credit.risk.portfolio_run

Population: each out-of-time window's loans, treated as if booked as one portfolio
(Illustrative framing). PDs are the champion's calibrated scores saved by the
validation run (data/processed/phase5/validation_scores.pkl), so every figure uses
the same scores as docs/validation_report.md. All loss and economics inputs are
Assumptions from configs/risk.toml, except the severity proxy (Measured) and the
realised charge-off proxy (Measured). Outputs: reports/phase5/portfolio/.
"""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.risk import engine, portfolio
from sme_credit.validation import loan_dates
from sme_credit.validation.run import SIZE_EDGES, SIZE_LABELS

WINDOWS = ("validation", "test", "stress")
PROTOCOL = {
    "validation": "out-of-time; PD calibration fitted here (leave-one-year-out)",
    "test": "out-of-time; EXPLORATORY",
    "stress": "out-of-time; descriptive",
}
CONCENTRATION = [
    "BorrState",
    "BusinessType",
    "size_band",
    "ProcessingMethod",
    "ApprovalFY",
]
SEGMENTS = ["size_band", "BusinessType", "BorrState"]
STRESS = {
    "pd_logit_shift": [-0.5, 0.0, 0.5, 1.0],
    "lgd_add": [0.0, 0.1, 0.2],
    "guarantee_honoured": [1.0, 0.9, 0.75, 0.5],
}


def run(root: Path) -> dict:
    cfg = tomllib.loads((root / "configs/experiments.toml").read_text("utf-8"))
    hcfg = tomllib.loads((root / "configs/hardening.toml").read_text("utf-8"))
    out = root / hcfg["paths"]["reports"] / "portfolio"
    out.mkdir(parents=True, exist_ok=True)
    pred = root / hcfg["paths"]["predictions"]
    a, econ, _ = engine.load_config(root / "configs/risk.toml", root=root)
    champ = json.loads((root / "reports/phase3/results.json").read_text("utf-8"))[
        "champion"
    ]

    sample = load_sample(root / cfg["experiment"]["sample"])
    masks = split_masks(
        sample, windows_from_spec(load_spec(root / cfg["experiment"]["spec"]))
    )
    df = loan_dates.load(root, sample, cache=pred / "loan_dates.pkl")
    df["size_band"] = pd.cut(
        df["GrossApproval"], SIZE_EDGES, labels=SIZE_LABELS, right=False
    )
    scores = pd.read_pickle(pred / "validation_scores.pkl")
    min_loans = hcfg["validation"]["min_segment_loans"]

    el_rows, conc_rows, seg_frames, raroc_rows, decile_rows = [], [], [], [], []
    grid = None
    for w in WINDOWS:
        idx = np.flatnonzero(np.asarray(masks[w]))
        part = df.iloc[idx]
        p = scores.loc[idx, f"cal_{champ}"].to_numpy()
        approved = part["GrossApproval"].to_numpy(float)
        guaranteed = part["SBAGuaranteedApproval"].to_numpy(float)
        b = portfolio.el_breakdown(p, approved, guaranteed, a)
        y = part["y"].to_numpy()
        realised = portfolio.realised_loss(y, part["GrossChargeOffAmount"].to_numpy())
        ead = b["ead"].sum()
        el_rows.append(
            {
                "window": w,
                "protocol": PROTOCOL[w],
                "loans": len(part),
                "ead_total": ead,
                "mean_pd": float(p.mean()),
                "observed_default_rate": float(y.mean()),
                "el_rate_gross": b["el_gross"].sum() / ead,
                "el_rate_guarantee_borne": b["el_guarantee_borne"].sum() / ead,
                "el_rate_lender": b["el_lender"].sum() / ead,
                # Five-year cumulative rates above. The annual average divides by the
                # horizon (uniform-timing Assumption), not a hazard-based rate.
                "el_rate_lender_annual_avg": b["el_lender"].sum()
                / ead
                / econ.pd_horizon_years,
                "el_rate_gross_annual_avg": b["el_gross"].sum()
                / ead
                / econ.pd_horizon_years,
                "realised_chargeoff_rate_gross": realised.sum() / ead,
                "evidence": "PD Measured (model output); LGD Measured proxy; "
                "guarantee honoured and CCF Assumptions; realised Measured proxy",
            }
        )

        frame = pd.DataFrame(
            {
                "pd": p,
                "ead": b["ead"],
                "el_gross": b["el_gross"],
                "el_lender": b["el_lender"],
                **{c: part[c].astype(str).to_numpy() for c in CONCENTRATION},
            }
        )
        for dim in CONCENTRATION:
            conc_rows.append({"window": w, **portfolio.concentration(frame, dim)})
        for dim in SEGMENTS:
            seg_frames.append(
                portfolio.segment_el(frame, dim, min_loans).assign(window=w)
            )

        lgd = engine.loss_given_default(engine.guarantee_share(approved, guaranteed), a)
        r = portfolio.raroc(p, lgd, b["ead"].to_numpy(), econ)
        q = np.nanquantile(r, [0.05, 0.25, 0.5, 0.75, 0.95])
        raroc_rows.append(
            {
                "window": w,
                **{
                    f"raroc_q{k:02d}": v
                    for k, v in zip((5, 25, 50, 75, 95), q, strict=True)
                },
                "share_above_cost_of_capital": float(
                    np.nanmean(r > econ.cost_of_capital)
                ),
                "cost_of_capital": econ.cost_of_capital,
                "evidence": "Assumption-driven (pricing, costs, capital ratio); "
                "PD Measured",
            }
        )
        dec = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False) + 1
        star = engine.breakeven_pd(lgd, b["ead"].to_numpy(), econ)
        for d, g in pd.DataFrame(
            {"d": dec, "pd": p, "y": y, "r": r, "star": star}
        ).groupby("d"):
            decile_rows.append(
                {
                    "window": w,
                    "pd_decile": int(d),
                    "loans": len(g),
                    "mean_pd": g["pd"].mean(),
                    "observed_default_rate": g["y"].mean(),
                    "median_raroc": g["r"].median(),
                    "median_breakeven_pd": g["star"].median(),
                    "share_pd_below_breakeven": float((g["pd"] < g["star"]).mean()),
                }
            )
        if w == "validation":
            grid = portfolio.stress_grid(
                p,
                approved,
                guaranteed,
                a,
                STRESS["pd_logit_shift"],
                STRESS["lgd_add"],
                STRESS["guarantee_honoured"],
            )

    def save(frame: pd.DataFrame, name: str, evidence: str | None = None) -> None:
        if evidence is not None:
            frame = frame.assign(evidence=evidence)
        frame.to_csv(out / name, index=False)

    save(pd.DataFrame(el_rows), "el_breakdown.csv")
    save(
        pd.DataFrame(conc_rows), "concentration.csv", "Measured (EAD = approved x CCF)"
    )
    save(
        pd.concat(seg_frames, ignore_index=True),
        "segment_el.csv",
        "PD Measured; EL uses Assumptions",
    )
    save(pd.DataFrame(raroc_rows), "raroc.csv")
    save(
        pd.DataFrame(decile_rows), "decile_economics.csv", "Assumption-driven economics"
    )
    save(
        grid,
        "stress_grid.csv",
        "Illustrative: shifts are not forecasts or macro-linked",
    )
    save(pd.DataFrame(portfolio.NOT_AVAILABLE), "not_available.csv")

    summary = {
        "champion": champ,
        "population": "each out-of-time window treated as one booked portfolio "
        "(Illustrative framing)",
        "lgd_source": a.lgd_source,
        "gross_lgd": a.gross_lgd,
        "ccf": a.ccf,
        "guarantee_honoured": a.guarantee_honoured,
        "economics": econ.__dict__,
        "horizon_conventions": {
            "pd_model_horizon_years": econ.pd_horizon_years,
            "expected_life_years": econ.expected_life_years,
            "el_rate_columns": "five-year cumulative (PD_5 x LGD x EAD / EAD); "
            "*_annual_avg columns divide by the horizon (Assumption)",
            "profit_and_raroc": "loan-life PD: 1-(1-PD_5)^(L/5) (constant hazard, "
            "Assumption); annual RAROC is lifetime return divided by capital-years",
            "breakeven_pd": "reported on the five-year PD scale",
        },
        "stress_axes": STRESS,
        "segment_min_loans": min_loans,
        "not_ifrs9": "No staging, no discounted lifetime ECL, no probability-weighted "
        "forward-looking scenarios. Not IFRS 9 and no compliance is claimed.",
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
