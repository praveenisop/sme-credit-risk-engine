# Demonstration walkthrough (about 10 minutes)

A route through the app for a technical reviewer. Start it locally with `uv run --locked streamlit run app/streamlit_app.py`, or open the deployed URL if one exists. Every borrower you enter is **synthetic**. Every Measured number comes from the bundled run outputs.

## 1. Executive dashboard (1 minute)

- Read the **limitations** box first: US SBA data, not validated for any lender's portfolio, not IFRS 9.
- The two metric rows separate **validation** (used for every decision) from **test** (exploratory: it was inspected during diagnosis).
- **The chart:** the raw model carries the high default level of its training years. Calibration brings the level down to validation. From FY2012 the observed rate keeps falling below the calibrated PD.
- **Point to make:** the hardest problem in this data is a moving base rate, not ranking.

## 2. Model comparison (1.5 minutes)

- Compare the four finalists and the Bayesian challenger on validation, then switch the window to test.
- In the calibration-choice table, isotonic wins narrowly over Platt for every finalist.
- In the candidate scatter, the full-window models look worse on raw log loss because of their default *level*. After calibration the full-window LightGBM is the best.
- **Point to make:** compare models after calibration if calibration is part of the deployed system.

## 3. Calibration (1 minute)

- Points on the reliability curve below the diagonal mean the model over-predicts.
- The by-year bars show the default rate falling within validation (FY2009 > FY2010 > FY2011). That is why a calibrator fitted there is too high for later years.

## 4. Explainability (1.5 minutes)

- **Global TreeSHAP importance:** processing method, guaranteed amount and state (project and borrower) matter most on validation.
- **Ablation:** removing `ProcessingMethod` costs the most. Adding NAICS helps a little, but NAICS is excluded because its "unknown" level proxies the pre-2001 era.
- **Leakage screen:** `TermInMonths` scores 0.927 on its own. Only about 9% of defaulted loans carry a whole-year term, against 77–85% of other loans.
- **Point to make:** the most valuable finding was a leak, found because a 0.95 ROC-AUC was treated as suspicious, not as success.

## 5. PD prediction (1.5 minutes)

- Keep the illustrative defaults and press **Estimate PD**.
- The **waterfall** shows each feature's contribution to the raw log-odds.
- The bundled app shows **no Bayesian interval**. The v1 posterior failed the convergence rule and was removed from the bundle in Phase 8 (see `docs/model_card.md`, Bayesian section). The interval-widening example (a territory with very few loans, such as AS) therefore cannot be shown in the app; the Bayesian diagnostics page still shows the reports.

## 6. Expected-loss calculator (2 minutes)

- The PD carries over from the prediction page.
- **Switch the view** from lender to gross: the SBA guarantee removes most of the lender's loss.
- **Change the interest rate and origination cost:** the break-even PD moves while the PD stays the same.
- **Point to make:** the PD model ranks risk. Price, loss severity, guarantee and costs set the cut-off.

## 7. Portfolio, monitoring and documentation (1.5 minutes)

- **Portfolio:** the expected-loss back-test against the realised charge-off proxy, by cohort. Under-predicted in FY2009, over-predicted afterwards.
- **Monitoring:** score PSI is small (0.02–0.04), but the calibration gap is large. Stable PSI does not mean stable calibration. `ProcessingMethod` is a structural feature: its category mix changes (total-variation distance 0.24–0.35 across cohorts, Measured), so its structural state is RED. This is reported separately and does not set the overall state. The legacy PSI for that feature is not interpretable because of vanished training levels. The Bayesian diagnostics table shows the R-hat caveat.
- **Documentation:** the responsible-use statement, the model card and the full limitations list.

## Questions a reviewer may ask

| Question | Short answer |
|---|---|
| Why is ROC-AUC only about 0.6–0.7? | Only loan attributes known at approval are available. There is no financial, bureau or transaction data. Leaky and era-coded fields were removed on purpose. |
| Why not use the test set to pick the model? | It was inspected during diagnosis, so it is reported as exploratory. Using it again would overstate performance. |
| Is this IFRS 9? | No. See [responsible_use.md](responsible_use.md). |
| Would this work for UK or German SME lending? | The methods transfer; the model and the numbers do not. See limitations item 33. |
