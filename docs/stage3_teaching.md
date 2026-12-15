# Stages 3–5: challengers, calibration, explanations, Bayesian modelling and expected loss

A step-by-step explanation of the methods added after the Phase 2 baseline, with the measured results that motivated each choice. Labels: **Measured** (from a run, source file named), **Assumption**, **Hypothesis**. Full tables: [model_card.md](model_card.md).

## 1. Why a leakage screen came first

**What happened (Measured).** The first LightGBM fits reached validation ROC-AUC of about 0.95, far above the Phase 2 logistic models (see [phase2_diagnosis.md](phase2_diagnosis.md)). A jump that large on out-of-time application data points to leakage, not to a better algorithm.

**Diagnosis (Measured, `reports/phase3/term_roundness_by_outcome.csv`).** In every window, 91% of loans charged off within five years carry a term that is not a whole number of years. For the other loans the figure is 15–23%. A real contractual term is almost always a whole number of years, so the recorded term appears to be revised after default (cause **Hypothesis**). A linear model can only use the *size* of the term. Trees can isolate exact values such as 53 or 66 months, which is why the leak showed up so strongly in LightGBM.

**The screen.** For each feature, fit a one-feature model on the training window and score validation. The ROC-AUC (probability that a random defaulter scores above a random non-defaulter) is

$$\text{AUC} = P(\hat s_{\text{default}} > \hat s_{\text{non-default}}).$$

An approval-time field rarely reaches 0.80 alone in this setting, so the pipeline stops above that limit (**Assumption**, stated in `configs/experiments.toml`). `TermInMonths` scores 0.927; the remaining features score 0.49–0.66.

## 2. Gradient boosting (LightGBM)

The model is an additive sum of $M$ small regression trees on the log-odds scale:

$$F_M(x) = F_0 + \sum_{m=1}^{M} \nu\, f_m(x), \qquad \hat p(x) = \sigma(F_M(x)).$$

Each new tree $f_m$ fits the negative gradient of the log loss at the current fit, which for the Bernoulli likelihood is the residual $y_i - \hat p_i$. LightGBM uses second-order information (gradient and Hessian $\hat p(1-\hat p)$) to choose splits and leaf values, with an L2 penalty $\lambda$ on leaf values:

$$w_{\text{leaf}}^* = -\frac{\sum g_i}{\sum h_i + \lambda}.$$

**Controls used (Assumption, small grid).** Learning rate $\nu = 0.05$; 200 or 500 trees; 15 or 63 leaves; at least 500 loans per leaf; $\lambda \in \{0, 10\}$. That is 8 candidates per training window. Shallow trees and large leaves were chosen because the signal is modest and the shift between eras is large. Deep trees fit era-specific patterns, not durable risk.

**Categorical handling.** States and processing methods are used natively. LightGBM sorts categories by their gradient statistics and splits the sorted list. A category not seen in training is passed as missing.

## 3. Two training windows, one rule

- Primary: FY1991–2003 (pre-crisis), chosen to avoid fitting the 2006–08 default spike.
- Challenger: FY1991–2008 (full development window).

Both windows go through the same grid and the same validation rule.

**Measured outcome (`reports/phase3/candidates.csv`).** On raw validation log loss, the primary window wins (logistic 0.2189 against 0.2466 for the full window). That advantage is mostly the *level*: the full window was trained at a 13% default rate, while validation sits at 5.8%. Once each finalist is calibrated on validation, the full-window LightGBM has the lowest out-of-fold log loss (0.2097) because it *ranks* better (raw validation ROC-AUC 0.695). It became the champion by the stated rule. This is the main lesson of the comparison: compare models **after** calibration if calibration will be part of the deployed system, or level differences masquerade as model quality.

## 4. Calibration on validation, evaluated honestly

**Platt scaling** fits two numbers on the logit scale:

$$\tilde p = \sigma\big(a + b\,\operatorname{logit}(\hat p)\big).$$

The intercept $a$ corrects the level and the slope $b$ corrects the spread. It is fitted by maximum likelihood with Newton's method (`fit_logit_line`). The log-likelihood is concave, so each step solves $H\,\delta = g$ with $g = X^\top(y-p)$ and $H = X^\top W X$, $W=\operatorname{diag}(p(1-p))$.

**Isotonic regression** finds the non-decreasing step function $m$ minimising $\sum_i (y_i - m(\hat p_i))^2$, using the pool-adjacent-violators algorithm. It is flexible, so it needs more data than Platt scaling. Its outputs are clipped to $[10^{-4}, 1-10^{-4}]$ because log loss is infinite at 0 and 1.

**Leave-one-year-out selection.** Validation has three approval years. For each year, the calibrator is fitted on the other two years and applied to the held-out year. The out-of-fold log loss chooses between none, Platt and isotonic. The chosen method is then refitted on all of validation and applied to test and stress. Measured: isotonic won for every finalist, narrowly ahead of Platt (for the champion, 0.2097 against 0.2104).

**Two side effects to understand.**

1. The out-of-fold validation ROC-AUC (0.676) is lower than the raw ROC-AUC (0.695). Each year is mapped by a *different* calibrator, so ranks are not comparable across years. On test, where a single calibrator is applied, raw and calibrated ROC-AUC agree (0.607 and 0.607). A monotone map cannot change ranking within one window, apart from ties.
2. The default rate keeps falling inside validation (8.8%, 5.2%, 3.8%), so a calibrator fitted on 2009–2011 is already too high for 2012–2014. Measured on test: mean PD 4.8% against 3.55% observed. Calibration fixes the level of the period it is fitted on. It cannot forecast a further shift.

## 5. Bootstrap intervals

For each window, 200 resamples of loans with replacement give the 2.5th and 97.5th percentiles of each metric (**Measured** intervals in the model card). Row resampling treats loans as independent. Loans approved in the same year share economic conditions, so these intervals are too narrow for statements about *future cohorts*. The Phase 2 cohort bootstrap showed that difference.

## 6. Explanations: TreeSHAP and linear terms

For a prediction $F(x)$ on the log-odds scale, the Shapley value of feature $j$ is

$$\phi_j = \sum_{S \subseteq N\setminus\{j\}} \frac{|S|!\,(|N|-|S|-1)!}{|N|!}\,\big[v(S\cup\{j\}) - v(S)\big],$$

the average marginal contribution of $j$ over all orderings of the features. The values add up exactly: $F(x) = \phi_0 + \sum_j \phi_j$. TreeSHAP computes them exactly for trees in polynomial time. LightGBM implements it (`pred_contrib=True`), so no extra dependency is needed, and a test checks that the sum reproduces the model's log-odds to $10^{-6}$. For logistic regression, the linear terms $\beta_j x_j$ play the same role.

The app shows global mean $|\phi_j|$ and mean $\phi_j$ by window. A feature whose *mean* contribution moves between windows is pushing a whole cohort's score: covariate shift seen through the model.

## 7. Drift: population stability index

$$\text{PSI} = \sum_b (a_b - e_b)\,\ln\frac{a_b}{e_b},$$

where $e_b$ and $a_b$ are the training and current shares in bin $b$. Numeric bins are the training deciles; categorical bins are levels. It is the symmetrised Kullback–Leibler divergence between the two binned distributions. Conventional reading (a rule of thumb): below 0.10 stable, above 0.25 large.

Measured (`reports/phase3/drift_*.csv`): the score PSI is small (0.02–0.04). `ProcessingMethod` has PSI 3.9–8.5, because new SBA programme types appear after 2008. `BusinessType` reaches 0.16–0.25. So the score distribution barely moved, but the default rate fell sharply. **Stable score PSI does not mean stable calibration**, which is why the monitoring page also tracks predicted minus observed default rate by cohort.

## 8. Bayesian hierarchical logistic regression

$$\operatorname{logit} p_i = \alpha + x_i^\top\beta + u_{s[i]},\qquad u_s = \sigma z_s,\; z_s \sim N(0,1),$$
$$\alpha \sim N(-2.5, 1.5),\quad \beta_j \sim N(0, 1),\quad \sigma \sim \text{HalfNormal}(0.5).$$

- **Partial pooling.** The state effects $u_s$ share a common scale $\sigma$ that the data estimates. A state with few loans is pulled towards zero, the national level; a large state keeps its own effect. Unpenalised fixed effects (v1) gave unstable state coefficients, and this is the principled fix.
- **Non-centred form.** Sampling $z_s$ instead of $u_s$ removes the "funnel" between $\sigma$ and $u$ that causes divergent transitions.
- **Exact aggregation.** With banded inputs, all loans in a cell share one linear predictor, so $\prod_i p^{y_i}(1-p)^{1-y_i} = \prod_{\text{cells}} p^{k}(1-p)^{n-k}$. NUTS then runs on about 15,000 cells instead of 470,000 loans, with no approximation.
- **NUTS** (No-U-Turn Sampler) is Hamiltonian Monte Carlo that adapts its path length. **R-hat** compares between-chain and within-chain variance: values near 1.00 mean the chains agree. **ESS** (effective sample size) is the number of independent draws the autocorrelated chain is worth. **Divergences** flag regions the sampler could not integrate accurately. All three are reported in the model card.
- **Prior sensitivity.** The model is refitted with tighter (0.5, 0.25) and wider (2.5, 1.0) priors on $(\beta, \sigma)$. If conclusions change, the data are not informative enough to overrule the prior.
- **Posterior predictive check.** For each posterior draw, simulate one default outcome per loan and count defaults by approval year. Observed counts outside the 90% interval show where the model's assumptions fail. A constant base rate is the obvious candidate here.
- **Uncertainty for one applicant.** The app reports the 90% credible interval of PD for the synthetic borrower. A state never seen in training draws $u \sim N(0, \sigma)$, so its interval widens.

**Measured results (`reports/phase3/bayes/summary.json`).**

- **Sampling quality.** There were 0 divergences under all three priors. Max R-hat was 1.017–1.027 and min bulk ESS 200–241. R-hat is above the strict 1.01 guideline, so the intervals are approximate; a longer run is the fix.
- **State variation.** $\sigma \approx 0.32$ under every prior. A state one standard deviation above average has odds about $e^{0.32} \approx 1.38$ times the national level.
- **Prior sensitivity.** Validation log loss is identical to four decimals across priors. 469,000 loans overwhelm any of these priors.
- **Performance.** Calibrated validation log loss is 0.2132, against 0.2097 for the champion, so the Bayesian model remains a challenger. Its value is uncertainty and partial pooling, not better ranking.
- **Posterior predictive check.** Observed yearly counts fall outside the 90% interval in all 21 years. Above all, it predicts 3,200–3,900 defaults per year for FY2010–2014, against 1,300–2,000 observed. A model with no time term cannot represent a moving base rate. The check shows this misfit directly, which is its purpose.

## 9. Expected loss and the lending decision

$$\text{EL} = \text{PD}\times\text{LGD}\times\text{EAD}.$$

- **PD**: the calibrated champion.
- **EAD** = approved amount × CCF (**Assumption**, CCF = 1).
- **LGD**: the **Measured proxy**, total charge-off ÷ approved amount, amount-weighted over FY1991–2003, value 0.626. It is not economic LGD: there are no recoveries, costs or discounting. Because it already contains the balance-at-default share, the engine refuses any CCF other than 1 with it.
- **Lender view**: LGD × (1 − guarantee share × honoured share), where the honoured share is an **Assumption**.

**Expected profit** over expected life $L$, with a defaulting loan earning for $tL$ years:

$$\Pi(\text{PD}) = C\,L\,\big(1-\text{PD}(1-t)\big) - \text{PD}\cdot\text{LGD}\cdot\text{EAD} - \text{origination},$$

where $C$ is net carry per year (margin minus capital and servicing cost). $\Pi$ is linear in PD, so the decision "approve iff $\Pi > 0$" equals "approve iff PD < PD*", with

$$\text{PD}^* = \frac{C L - \text{origination}}{\text{LGD}\cdot\text{EAD} + L(1-t)C}.$$

**Measured under the illustrative economics (`reports/phase4/decision_analysis.csv`).** The SBA guarantee reduces the lender's loss severity so much that the median break-even PD for approved loans is about 0.59. The 8–13% of loans declined are all under $100,000 in every window (median $10,000), and for 70–74% of them the break-even PD is zero, so fixed costs decide them (`reports/phase8/decline_size_check.csv`). A PD model ranks risk; price, severity, guarantee and costs decide where the line falls.

**Back-test (Measured, `el_backtest_by_cohort.csv`).** The gross EL rate is 1.7–2.0% per cohort, against a realised charge-off proxy of 1.1–2.9%. FY2009 is under-predicted and later years are over-predicted, mirroring the PD calibration gap in section 4.
