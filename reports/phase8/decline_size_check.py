"""Phase 8 check: are declined loans small, and are they driven by fixed costs?

Writes reports/phase8/decline_size_check.csv (aggregates only).
Run: uv run --locked python -I reports/phase8/decline_size_check.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from sme_credit.dataset import load_sample, load_spec, split_masks, windows_from_spec
from sme_credit.modelling import artifacts
from sme_credit.risk import engine
from sme_credit.risk.run import champion_path, score

ROOT = Path(".")
cid, path = champion_path(ROOT)
payload, _ = artifacts.load(path)
a, econ, _ = engine.load_config(ROOT / "configs/risk.toml", root=ROOT)
df = load_sample(ROOT / "data/processed/sba_7a_modelling_sample.csv.gz")
masks = split_masks(df, windows_from_spec(load_spec(ROOT / "configs/modelling.toml")))
out = []
for w in ["validation", "test", "stress"]:
    part = df[masks[w]]
    pd_ = score(payload, part)
    approved = part["GrossApproval"].to_numpy()
    g = engine.guarantee_share(approved, part["SBAGuaranteedApproval"].to_numpy())
    ead = engine.exposure_at_default(approved, a)
    lgd = engine.loss_given_default(g, a)
    prof = engine.expected_profit(pd_, lgd, ead, econ)
    approve = prof["expected_profit"].to_numpy() > econ.hurdle
    star = engine.breakeven_pd(lgd, ead, econ)
    dec = ~approve
    zero = star <= 0
    d = pd.DataFrame({"approved_amt": approved, "dec": dec, "zero_be": zero})
    out.append(
        {
            "window": w,
            "declined": int(dec.sum()),
            "declined_share": round(dec.mean(), 4),
            "declined_with_zero_breakeven_share": round(
                float((dec & zero).sum() / max(dec.sum(), 1)), 4
            ),
            "declined_amount_p50": float(np.median(approved[dec])),
            "declined_amount_p90": float(np.quantile(approved[dec], 0.9)),
            "approved_amount_p50": float(np.median(approved[approve])),
            "share_declined_under_100k": round(
                float((dec & (approved < 100_000)).sum() / max(dec.sum(), 1)), 4
            ),
            "share_declined_under_50k": round(
                float((dec & (approved < 50_000)).sum() / max(dec.sum(), 1)), 4
            ),
        }
    )

res = pd.DataFrame(out)
res["evidence"] = "Measured (Assumptions: risk.toml economics)"
res.to_csv("reports/phase8/decline_size_check.csv", index=False)
print(res.to_string(index=False))
print(
    "breakeven zero-share of all loans (validation):",
    round(float((star <= 0).mean()), 4),
)
