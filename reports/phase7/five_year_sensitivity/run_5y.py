"""Five-year expected-life sensitivity of the decision analysis.

Reproduces reports/phase4/decision_analysis.csv (3-year life) with the same code path,
then runs the identical computation with expected_life_years = 5 (risk_5y.toml, the
configs/risk.toml copy with that one value changed). Reads the registered champion and
the aggregate inputs; writes only to the output directory given on the command line.
It does not overwrite reports/phase4/ or configs/risk.toml.

Command (from the repository root):
    uv run --locked python -I reports/phase7/five_year_sensitivity/run_5y.py \
        <output_dir> reports/phase7/five_year_sensitivity/risk_5y.toml
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts
from sme_credit.risk import engine
from sme_credit.risk.run import champion_path, score

ROOT = Path(".")
OUT = Path(sys.argv[1])
CFG_5Y = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
cid, path = champion_path(ROOT)
payload, meta = artifacts.load(path)
df = load_sample(ROOT / "data/processed/sba_7a_modelling_sample.csv.gz")
masks = split_masks(df, windows_from_spec(load_spec(ROOT / "configs/modelling.toml")))
deid = pd.read_csv(
    ROOT / "data/interim/sba_7a_deidentified.csv.gz",
    usecols=["source_file", "source_row", "GrossChargeOffAmount"],
    low_memory=False,
)
# Score once; the PD does not depend on the economics.
scored = {}
for w in ["validation", "test", "stress"]:
    part = df[masks[w]].merge(
        deid, on=["source_file", "source_row"], how="left", validate="one_to_one"
    )
    scored[w] = (part, score(payload, part))
print("champion", cid, "sha", meta["artifact_sha256"][:12], flush=True)


def decisions(cfg_path):
    a, econ, _ = engine.load_config(cfg_path, root=ROOT)
    rows = []
    for w, (part, pd_) in scored.items():
        approved = part["GrossApproval"].to_numpy()
        guaranteed = part["SBAGuaranteedApproval"].to_numpy()
        y = part["y"].to_numpy()
        g = engine.guarantee_share(approved, guaranteed)
        ead = engine.exposure_at_default(approved, a)
        lgd_lender = engine.loss_given_default(g, a)
        profit = engine.expected_profit(pd_, lgd_lender, ead, econ)
        approve = profit["expected_profit"].to_numpy() > econ.hurdle
        star = engine.breakeven_pd(lgd_lender, ead, econ)
        realised = np.where(y == 1, part["GrossChargeOffAmount"].to_numpy(), 0.0)
        years_obs = econ.expected_life_years * np.where(
            y == 1, econ.default_timing, 1.0
        )
        carry_obs = engine.net_carry_per_year(ead, econ) * years_obs
        sim = (
            carry_obs
            - realised * (1 - g * a.guarantee_honoured)
            - econ.origination_cost
        )
        for label, m in (("approved", approve), ("declined", ~approve)):
            n = int(m.sum())
            rows.append(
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
                    "simulated_realised_profit_total": float(sim[m].sum()),
                    "median_breakeven_pd": float(np.median(star[m])) if n else np.nan,
                    "expected_life_years": econ.expected_life_years,
                }
            )
    return pd.DataFrame(rows)


base = decisions(ROOT / "configs/risk.toml")
saved = pd.read_csv(ROOT / "reports/phase4/decision_analysis.csv")
num = [c for c in saved.columns if c not in ("window", "group")]
diff = base[num].to_numpy(float) - saved[num].to_numpy(float)
print(
    "REPRODUCTION max abs diff vs saved 3y decision_analysis.csv:",
    float(np.nanmax(np.abs(diff))),
    flush=True,
)
base.to_csv(OUT / "decision_analysis_3y_reproduced.csv", index=False)
five = decisions(CFG_5Y)
five.to_csv(OUT / "decision_analysis_5y.csv", index=False)
print("== 3y reproduced ==")
print(base.round(4).to_string())
print("== 5y ==")
print(five.round(4).to_string())
