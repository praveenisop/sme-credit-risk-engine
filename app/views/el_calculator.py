"""Expected-loss calculator and lending decision economics (all inputs editable)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sme_credit.risk import engine
from views.common import limitations_box, pct


def render(bundle) -> None:
    st.title("Expected-loss calculator")
    a0, e0, scenarios = bundle.risk
    st.markdown(
        r"""
$$\text{EL} = \text{PD} \times \text{LGD} \times \text{EAD}$$
**PD** comes from the model (or type your own). **EAD** = approved amount × CCF. **LGD**: either the
**measured severity proxy** from SBA charge-offs (charge-off ÷ approved amount, amount-weighted,
FY1991–2003, gross of the guarantee; *not* economic LGD: no recoveries, costs or discounting), or an
**assumed** value. In the *lender view* the honoured SBA guarantee removes its share of the loss.
Everything else on this page is an **Assumption** you can change. This is not an IFRS 9 calculation.
"""
    )
    limitations_box()
    last = st.session_state.get("last_pd")
    if last is None:
        last = {"pd": 0.05, "gross": 150_000.0, "share": 0.75}
        st.caption(
            "Starting values are **Illustrative**. Estimate a PD on the *PD prediction* page to "
            "carry it over here."
        )
    else:
        st.caption(
            "PD, amount and guaranteed share carried over from the *PD prediction* page "
            "(**Illustrative** synthetic borrower)."
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Loan**")
        pd_in = st.number_input(
            "PD (5-year)", 0.0, 1.0, float(round(last["pd"], 4)), 0.005, format="%.4f"
        )
        gross = st.number_input(
            "Approved amount (USD)", 1_000.0, 5_000_000.0, float(last["gross"]), 5_000.0
        )
        share = st.slider("SBA guaranteed share", 0.0, 0.9, float(last["share"]), 0.05)
    with c2:
        st.markdown("**Loss assumptions**")
        mode = st.radio(
            "LGD basis",
            ["severity_proxy", "assumed"],
            format_func={
                "severity_proxy": f"Measured proxy ({a0.gross_lgd:.3f})",
                "assumed": "Assumed value",
            }.get,
        )
        lgd_val = (
            a0.gross_lgd
            if mode == "severity_proxy"
            else st.slider("Assumed gross LGD", 0.0, 1.0, 0.45, 0.05)
        )
        ccf = 1.0 if mode == "severity_proxy" else st.slider("CCF", 0.1, 1.0, 1.0, 0.05)
        view = st.radio("View", ["lender", "gross"], horizontal=True)
        honoured = st.slider(
            "Share of guarantee honoured", 0.0, 1.0, a0.guarantee_honoured, 0.05
        )
        scen = st.selectbox(
            "Scenario (Assumption)",
            list(scenarios),
            help="; ".join(
                f"{k}: PD log-odds shift {v.get('pd_logit_shift', 0.0):+.2f}, "
                f"LGD add-on {v.get('lgd_add', 0.0):+.2f}"
                for k, v in scenarios.items()
            ),
        )
    with c3:
        st.markdown("**Economics (Assumptions)**")
        rate = st.number_input(
            "Annual interest rate", 0.0, 0.5, e0.annual_rate, 0.005, format="%.3f"
        )
        fund = st.number_input(
            "Funding cost", 0.0, 0.5, e0.funding_cost, 0.005, format="%.3f"
        )
        life = st.number_input(
            "Expected life (years)", 0.5, 25.0, e0.expected_life_years, 0.5
        )
        orig = st.number_input(
            "Origination cost (USD)", 0.0, 50_000.0, e0.origination_cost, 100.0
        )
        serv = st.number_input(
            "Servicing cost per year (USD)",
            0.0,
            10_000.0,
            e0.servicing_cost_per_year,
            50.0,
        )

    try:
        a = engine.Assumptions(
            ccf=ccf,
            lgd_mode=mode,
            gross_lgd=lgd_val,
            view=view,
            guarantee_honoured=honoured,
            lgd_source=a0.lgd_source if mode == "severity_proxy" else "Assumption",
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    e = replace(
        e0,
        annual_rate=rate,
        funding_cost=fund,
        expected_life_years=life,
        origination_cost=orig,
        servicing_cost_per_year=serv,
    )
    s = scenarios[scen]
    p = engine.shift_pd([pd_in], s.get("pd_logit_shift", 0.0))
    g = engine.guarantee_share([gross], [gross * share])
    lgd = engine.loss_given_default(g, a, s.get("lgd_add", 0.0))
    ead = engine.exposure_at_default([gross], a)
    el = engine.expected_loss(p, lgd, ead)[0]
    prof = engine.expected_profit(p, lgd, ead, e).iloc[0]
    star = engine.breakeven_pd(lgd, ead, e)[0]

    st.divider()
    m = st.columns(5)
    m[0].metric("Scenario PD", pct(p[0], 2))
    m[1].metric("LGD used", pct(lgd[0], 1))
    m[2].metric("Expected loss", f"${el:,.0f}", help=f"{pct(el / ead[0], 2)} of EAD")
    m[3].metric("Expected profit", f"${prof['expected_profit']:,.0f}")
    m[4].metric("Break-even PD", pct(star, 2))
    st.caption(
        f"Scenario **{scen}** (Assumption): PD log-odds shift "
        f"{s.get('pd_logit_shift', 0.0):+.2f}, LGD add-on {s.get('lgd_add', 0.0):+.2f}. "
        "Outputs combine the PD with the assumptions above: they are not Measured results."
    )
    verdict = "APPROVE" if prof["expected_profit"] > e.hurdle else "DECLINE"
    (st.success if verdict == "APPROVE" else st.error)(
        f"Economics say **{verdict}** at these assumptions: approve while PD < break-even PD ({pct(star, 2)})."
    )
    st.markdown(
        r"""
**Why break-even PD.** Expected profit is linear in PD:
$\Pi(\text{PD}) = A - B\cdot\text{PD}$ with $A = L\,C - \text{origination}$ and
$B = \text{LGD}\cdot\text{EAD} + L(1-t)\,C$, where $C$ is net carry per year (margin minus capital and
servicing cost), $L$ the expected life and $t$ the share of life a defaulting loan earns. The model's PD
is a five-year cumulative probability. It is converted to the loan-life PD, $1-(1-\text{PD})^{L/5}$
(constant-hazard **Assumption**), so expected loss covers the same years as the carry. The break-even
PD above is on the five-year scale, so it can be compared with the model's PD directly.
The PD model ranks and sizes risk; the price, the loss severity and the costs decide where the line goes.
The same PD can be profitable at one price and loss-making at another.
"""
    )

    st.subheader("Sensitivity: expected loss rate for this loan")
    shifts = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    adds = np.array([-0.1, 0.0, 0.1, 0.2])
    grid = engine.sensitivity_grid([pd_in], [gross], [gross * share], a, shifts, adds)
    heat = grid.pivot(index="lgd_add", columns="pd_logit_shift", values="el_rate")
    fig = px.imshow(
        heat,
        text_auto=".2%",
        aspect="auto",
        color_continuous_scale="Reds",
        labels={"x": "PD shift (log-odds)", "y": "LGD add-on", "color": "EL rate"},
    )
    st.plotly_chart(fig, width="stretch")
    st.caption(
        "A log-odds shift of +0.5 multiplies the odds of default by e^0.5 ≈ 1.65."
    )
    st.markdown("**Expected-profit breakdown (USD, from the assumptions above)**")
    st.dataframe(pd.DataFrame([prof]).T.rename(columns={0: "value"}), width="stretch")
