"""Portfolio economics on top of the Phase 4 engine (pure functions, no I/O).

Adds, without changing ``risk.engine``:
- an explicit split of expected loss into gross, guarantee-borne and lender-retained;
- risk-adjusted return on capital (RAROC) under a simple capital-ratio assumption;
- concentration (Herfindahl-Hirschman index, top shares) and EL by segment;
- a portfolio stress grid over PD shift, LGD add-on and guarantee honouring;
- a register of quantities the data cannot provide (Not Available).

Every input that is not a model PD is an Assumption from configs/risk.toml. Nothing
here is IFRS 9 expected credit loss: no staging, no lifetime ECL with discounting,
no probability-weighted forward-looking scenarios, no amortising EAD.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sme_credit.risk import engine
from sme_credit.risk.engine import Assumptions, Economics

NOT_AVAILABLE = [
    {
        "quantity": "Economic LGD (recoveries net of workout costs, discounted)",
        "status": "Not Available",
        "reason": "The SBA file has no recovery cash flows, workout costs or "
        "resolution dates beyond charge-off.",
        "used_instead": "Charge-off severity proxy (GrossChargeOffAmount / approved "
        "amount), Measured; or an assumed LGD (Assumption).",
    },
    {
        "quantity": "Exposure at default (balance at default)",
        "status": "Not Available",
        "reason": "No balance history or amortisation schedule; only approved amounts.",
        "used_instead": "Approved amount x CCF (Assumption). The severity proxy "
        "already embeds the balance-at-default share, so it is paired with CCF 1.",
    },
    {
        "quantity": "Recoveries and guarantee payments actually received",
        "status": "Not Available",
        "reason": "Guarantee purchase and recovery amounts are not in the file.",
        "used_instead": "Guaranteed share x share honoured (Assumption, default 1.0).",
    },
    {
        "quantity": "Pricing (interest rate, fees) per loan",
        "status": "Not Available",
        "reason": "The public file has no loan-level pricing usable for margins.",
        "used_instead": "A single annual rate and funding cost (Assumptions).",
    },
    {
        "quantity": "True default date",
        "status": "Not Available",
        "reason": "Only ChargeOffDate, an accounting event after delinquency.",
        "used_instead": "Charge-off date as an observed proxy.",
    },
    {
        "quantity": "Macroeconomic scenario linkage",
        "status": "Not Available",
        "reason": "No macro model is fitted; scenario shifts are not linked to any "
        "economic forecast.",
        "used_instead": "Illustrative PD log-odds shifts and LGD add-ons.",
    },
]


def el_breakdown(
    pd_,
    approved,
    guaranteed,
    a: Assumptions,
    lgd_add: float = 0.0,
    honoured: float | None = None,
) -> pd.DataFrame:
    """Gross EL = guarantee-borne EL + lender-retained EL, per loan.

    gross    = PD x LGD_gross x EAD
    lender   = PD x LGD_gross x (1 - g x h) x EAD
    borne by guarantor = gross - lender  (= PD x LGD_gross x g x h x EAD)
    """
    h = a.guarantee_honoured if honoured is None else float(honoured)
    gross_a = Assumptions(**{**a.__dict__, "view": "gross"})
    lender_a = Assumptions(**{**a.__dict__, "view": "lender", "guarantee_honoured": h})
    ead = engine.exposure_at_default(approved, a)
    g = engine.guarantee_share(approved, guaranteed)
    gross = engine.expected_loss(
        pd_, engine.loss_given_default(g, gross_a, lgd_add), ead
    )
    lender = engine.expected_loss(
        pd_, engine.loss_given_default(g, lender_a, lgd_add), ead
    )
    return pd.DataFrame(
        {
            "ead": ead,
            "el_gross": gross,
            "el_guarantee_borne": gross - lender,
            "el_lender": lender,
        }
    )


def raroc(pd_, lgd, ead, e: Economics) -> np.ndarray:
    """Risk-adjusted return on capital per loan, as an average per capital-year.

    RAROC = (net income x exposure-years - EL_life - origination)
            / (capital ratio x EAD x exposure-years)
    Numerator and denominator cover the same loan-life years, with EL_life from the
    loan-life PD (engine.loan_life_pd). The ratio is therefore an average annual
    return on capital, not a cumulative figure. Capital is a flat ratio of EAD
    (Assumption), not an economic-capital model. Undefined (NaN) for zero exposure.
    """
    pd_, lgd, ead = (
        np.asarray(pd_, float),
        np.asarray(lgd, float),
        np.asarray(ead, float),
    )
    pd_life = engine.loan_life_pd(pd_, e)  # same life-consistent PD as expected_profit
    years = e.expected_life_years * (1.0 - pd_life * (1.0 - e.default_timing))
    income = (
        ead * (e.annual_rate - e.funding_cost) - e.servicing_cost_per_year
    ) * years
    numer = income - engine.expected_loss(pd_life, lgd, ead) - e.origination_cost
    capital_years = e.capital_ratio * ead * years
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(capital_years > 0, numer / capital_years, np.nan)


def hhi(weights) -> float:
    """Herfindahl-Hirschman index of shares (1/n for equal shares, 1 for one name)."""
    w = np.asarray(weights, float)
    total = w.sum()
    if total <= 0:
        return float("nan")
    s = w / total
    return float(np.sum(s * s))


def concentration(frame: pd.DataFrame, by: str, weight: str = "ead") -> dict:
    grp = frame.groupby(by, observed=True)[weight].sum().sort_values(ascending=False)
    shares = grp / grp.sum()
    h = hhi(grp.to_numpy())
    return {
        "dimension": by,
        "groups": int(len(grp)),
        "hhi": h,
        "effective_groups": 1.0 / h if h > 0 else float("nan"),
        "top1_share": float(shares.iloc[:1].sum()),
        "top3_share": float(shares.iloc[:3].sum()),
        "top5_share": float(shares.iloc[:5].sum()),
        "largest_group": str(grp.index[0]),
    }


def segment_el(frame: pd.DataFrame, by: str, min_loans: int) -> pd.DataFrame:
    """EL by segment; segments under ``min_loans`` are pooled into "other (small)".

    Pooling (not dropping) keeps portfolio totals exact while no small group is
    shown on its own.
    """
    counts = frame[by].astype(str).map(frame[by].astype(str).value_counts())
    level = frame[by].astype(str).where(counts >= min_loans, "other (small)")
    g = frame.assign(level=level).groupby("level")
    out = g.agg(
        loans=("ead", "size"),
        ead=("ead", "sum"),
        el_gross=("el_gross", "sum"),
        el_lender=("el_lender", "sum"),
        mean_pd=("pd", "mean"),
    ).reset_index()
    out.insert(0, "segment", by)
    out["ead_share"] = out["ead"] / out["ead"].sum()
    out["el_lender_share"] = out["el_lender"] / out["el_lender"].sum()
    out["el_rate_lender"] = out["el_lender"] / out["ead"]
    return out.sort_values("ead", ascending=False)


def stress_grid(
    pd_, approved, guaranteed, a: Assumptions, pd_shifts, lgd_adds, honoured_levels
) -> pd.DataFrame:
    """Portfolio EL rates over PD shift x LGD add-on x guarantee honoured."""
    rows = []
    for s in pd_shifts:
        p = engine.shift_pd(pd_, s)
        for add in lgd_adds:
            for h in honoured_levels:
                b = el_breakdown(p, approved, guaranteed, a, lgd_add=add, honoured=h)
                ead = b["ead"].sum()
                rows.append(
                    {
                        "pd_logit_shift": s,
                        "lgd_add": add,
                        "guarantee_honoured": h,
                        "mean_pd": float(p.mean()),
                        "el_rate_gross": float(b["el_gross"].sum() / ead),
                        "el_rate_lender": float(b["el_lender"].sum() / ead),
                    }
                )
    return pd.DataFrame(rows)


def realised_loss(y, amounts) -> np.ndarray:
    """Charge-off amount for defaulted loans, 0 for the rest.

    A defaulted loan with a missing amount has an UNKNOWN loss, not a zero loss, so
    it raises rather than being filled. A recorded amount of 0 is a valid value and
    is kept. Non-defaulted loans have no charge-off by definition, so a missing amount
    there is 0.
    """
    y = np.asarray(y)
    a = np.asarray(amounts, dtype=float)
    charged = y == 1
    unknown = int((charged & ~np.isfinite(a)).sum())
    if unknown:
        raise ValueError(
            f"{unknown} charged-off loans have no charge-off amount; the loss is "
            "unknown, not zero. Resolve the records before computing realised loss."
        )
    return np.where(charged, a, 0.0)
