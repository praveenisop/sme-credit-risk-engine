"""PD x LGD x EAD, scenarios, sensitivity and lending decision economics.

All functions are vectorised over loans and pure (no I/O), so the Streamlit app and
the batch runner use exactly the same arithmetic.

Expected loss over the modelling horizon (five years, matching the PD target):
    EL = PD x LGD x EAD

Predictive risk versus a lending decision: PD answers "how likely is this loan to
charge off within five years?". A lending decision also needs what is lost if it
does (LGD x EAD), what is earned if it does not (margin x exposure time) and what it
costs to originate, service and hold capital against. The same PD can be a good loan
at one price and a bad loan at another.
"""

from __future__ import annotations

import json
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=float)


def _check_unit(name: str, x: np.ndarray) -> None:
    if np.any(~np.isfinite(x)) or np.any((x < 0) | (x > 1)):
        raise ValueError(f"{name} must be finite and within [0, 1]")


@dataclass(frozen=True)
class Assumptions:
    ccf: float
    lgd_mode: str
    gross_lgd: float  # resolved: measured severity proxy or assumed LGD
    view: str  # "gross" or "lender"
    guarantee_honoured: float
    lgd_source: str

    def __post_init__(self) -> None:
        if self.lgd_mode not in {"severity_proxy", "assumed"}:
            raise ValueError(f"unknown lgd mode: {self.lgd_mode}")
        if self.view not in {"gross", "lender"}:
            raise ValueError(f"unknown view: {self.view}")
        if self.lgd_mode == "severity_proxy" and self.ccf != 1.0:
            raise ValueError(
                "the severity proxy already contains the balance-at-default share; "
                "pair it with ccf = 1.0"
            )
        _check_unit("gross_lgd", _arr(self.gross_lgd))
        _check_unit("guarantee_honoured", _arr(self.guarantee_honoured))
        if self.ccf <= 0:
            raise ValueError("ccf must be positive")


@dataclass(frozen=True)
class Economics:
    annual_rate: float
    funding_cost: float
    expected_life_years: float
    default_timing: float
    origination_cost: float
    servicing_cost_per_year: float
    capital_ratio: float
    cost_of_capital: float
    hurdle: float = 0.0
    # Horizon of the PD model's target (five-year cumulative charge-off incidence).
    pd_horizon_years: float = 5.0


def load_config(
    path: Path, root: Path | None = None
) -> tuple[Assumptions, Economics, dict[str, dict]]:
    """Read configs/risk.toml and resolve the LGD value it points to."""
    cfg = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    lgd = cfg["lgd"]
    if lgd["mode"] == "severity_proxy":
        sev_path = (root or Path(".")) / lgd["severity_file"]
        sev = json.loads(sev_path.read_text(encoding="utf-8"))
        gross_lgd = float(sev["primary_training_FY1991_2003"]["amount_weighted"])
        source = f"Measured proxy ({lgd['severity_file']}, amount-weighted FY1991-2003)"
    else:
        gross_lgd = float(lgd["assumed_lgd"])
        source = "Assumption"
    a = Assumptions(
        ccf=float(cfg["ead"]["ccf"]),
        lgd_mode=lgd["mode"],
        gross_lgd=gross_lgd,
        view=lgd["view"],
        guarantee_honoured=float(lgd["guarantee_honoured"]),
        lgd_source=source,
    )
    return a, Economics(**cfg["economics"]), dict(cfg["scenarios"])


# ---- components -------------------------------------------------------------------


def exposure_at_default(approved: Any, a: Assumptions) -> np.ndarray:
    approved = _arr(approved)
    if np.any(approved < 0):
        raise ValueError("approved amount must be non-negative")
    return approved * a.ccf


def guarantee_share(approved: Any, guaranteed: Any) -> np.ndarray:
    approved, guaranteed = _arr(approved), _arr(guaranteed)
    share = np.divide(
        guaranteed, approved, out=np.zeros_like(approved), where=approved > 0
    )
    return np.clip(share, 0.0, 1.0)


def loss_given_default(
    g_share: Any, a: Assumptions, lgd_add: float = 0.0
) -> np.ndarray:
    """Gross LGD plus a stress add-on, less the honoured guarantee in lender view.

    Lender view: the SBA bears the guaranteed share of the loss, so the lender keeps
    LGD x (1 - g x h), where g is the guarantee share and h the share honoured.
    """
    g_share = _arr(g_share)
    gross = np.clip(a.gross_lgd + lgd_add, 0.0, 1.0)
    if a.view == "gross":
        return np.full_like(g_share, gross)
    return gross * (1.0 - g_share * a.guarantee_honoured)


def expected_loss(pd_: Any, lgd: Any, ead: Any) -> np.ndarray:
    pd_, lgd, ead = _arr(pd_), _arr(lgd), _arr(ead)
    _check_unit("PD", pd_)
    _check_unit("LGD", lgd)
    return pd_ * lgd * ead


def shift_pd(pd_: Any, logit_shift: float) -> np.ndarray:
    """Stress PD on the log-odds scale: odds are multiplied by exp(shift)."""
    p = np.clip(_arr(pd_), 1e-12, 1 - 1e-12)
    z = np.log(p / (1 - p)) + logit_shift
    return 1.0 / (1.0 + np.exp(-z))


def scenario_table(
    pd_, approved, guaranteed, a: Assumptions, scenarios: dict[str, dict]
) -> pd.DataFrame:
    ead = exposure_at_default(approved, a)
    g = guarantee_share(approved, guaranteed)
    rows = []
    for name, s in scenarios.items():
        p = shift_pd(pd_, s.get("pd_logit_shift", 0.0))
        lgd = loss_given_default(g, a, s.get("lgd_add", 0.0))
        el = expected_loss(p, lgd, ead)
        rows.append(
            {
                "scenario": name,
                "mean_pd": float(p.mean()),
                "mean_lgd": float(lgd.mean()),
                "total_ead": float(ead.sum()),
                "total_expected_loss": float(el.sum()),
                "el_rate": float(el.sum() / ead.sum())
                if ead.sum() > 0
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def sensitivity_grid(
    pd_, approved, guaranteed, a: Assumptions, pd_shifts, lgd_adds
) -> pd.DataFrame:
    """EL rate over a grid of PD log-odds shifts and LGD add-ons."""
    ead = exposure_at_default(approved, a)
    g = guarantee_share(approved, guaranteed)
    rows = []
    for s in pd_shifts:
        p = shift_pd(pd_, s)
        for add in lgd_adds:
            el = expected_loss(p, loss_given_default(g, a, add), ead)
            rows.append(
                {
                    "pd_logit_shift": s,
                    "lgd_add": add,
                    "el_rate": float(el.sum() / ead.sum()),
                }
            )
    return pd.DataFrame(rows)


# ---- decision economics ------------------------------------------------------------


def net_carry_per_year(ead: np.ndarray, e: Economics) -> np.ndarray:
    """Net income per exposure-year: margin minus servicing and capital cost."""
    margin = e.annual_rate - e.funding_cost
    return (
        ead * (margin - e.capital_ratio * e.cost_of_capital) - e.servicing_cost_per_year
    )


def loan_life_pd(pd_horizon, e: Economics) -> np.ndarray:
    """Cumulative PD over the loan's expected life, from the horizon PD.

    Assumption (constant hazard): S(L) = S(H) ** (L / H), so
    PD_life = 1 - (1 - PD_H) ** (L / H), with H = pd_horizon_years (five, the PD
    target) and L = expected_life_years. The PD model is not refitted for this.
    """
    return 1.0 - (1.0 - _arr(pd_horizon)) ** (
        e.expected_life_years / e.pd_horizon_years
    )


def horizon_pd_from_life(pd_life, e: Economics) -> np.ndarray:
    """Inverse of loan_life_pd: the horizon PD that gives pd_life over the loan life."""
    return 1.0 - (1.0 - _arr(pd_life)) ** (e.pd_horizon_years / e.expected_life_years)


def expected_profit(pd_, lgd, ead, e: Economics) -> pd.DataFrame:
    """Expected profit per loan over its expected life, with life-consistent PD.

    The PD input is the five-year cumulative PD. It is converted to the loan-life PD
    (loan_life_pd) so that expected loss covers the same years as the carry.
    Exposure-years = L x (1 - PD_life x (1 - t)): a loan that defaults earns for t x L
    years on average.
    Profit = net carry x exposure-years - PD_life x LGD x EAD - origination.
    """
    pd_h, lgd, ead = _arr(pd_), _arr(lgd), _arr(ead)
    pd_life = loan_life_pd(pd_h, e)
    years = e.expected_life_years * (1.0 - pd_life * (1.0 - e.default_timing))
    carry = net_carry_per_year(ead, e) * years
    loss = expected_loss(pd_life, lgd, ead)
    profit = carry - loss - e.origination_cost
    return pd.DataFrame(
        {
            "pd_horizon": pd_h,
            "pd_life": pd_life,
            "exposure_years": years,
            "net_carry": carry,
            "expected_loss_life": loss,
            "expected_profit": profit,
        }
    )


def breakeven_pd(lgd, ead, e: Economics) -> np.ndarray:
    """PD at which expected profit equals the hurdle (profit is linear in PD).

    profit(PD) = A - B x PD with
        A = L x C - origination,  B = LGD x EAD + L x (1 - t) x C,  C = net carry.
    Break-even PD* = (A - hurdle) / B, clipped to [0, 1]. Approve when PD < PD*.
    """
    lgd, ead = _arr(lgd), _arr(ead)
    c = net_carry_per_year(ead, e)
    L, t = e.expected_life_years, e.default_timing
    A = L * c - e.origination_cost
    B = lgd * ead + L * (1 - t) * c
    with np.errstate(divide="ignore", invalid="ignore"):
        star_life = np.where(
            B > 0, (A - e.hurdle) / B, np.where(A > e.hurdle, 1.0, 0.0)
        )
    # Solved for the loan-life PD, then returned on the five-year horizon scale that
    # the PD model and the lending rule use.
    star_life = np.clip(star_life, 0.0, 1.0)
    return np.clip(horizon_pd_from_life(star_life, e), 0.0, 1.0)


def decide(pd_, lgd, ead, e: Economics) -> np.ndarray:
    """Approve when expected profit exceeds the hurdle."""
    return expected_profit(pd_, lgd, ead, e)["expected_profit"].to_numpy() > e.hurdle
