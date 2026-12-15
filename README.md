# SME Credit Risk Intelligence Engine

End-to-end SME credit-risk modelling and decision support on the public **US SBA 7(a)** loan file:

- a five-year probability-of-default (PD) model with temporal validation, calibration and explanations;
- a Bayesian hierarchical challenger;
- an expected-loss and lending-economics engine;
- a Streamlit application.

> **Scope and responsible use.** This is a learning and portfolio project on US government-guaranteed bank loans.
>
> - It is **not** validated for any lender's portfolio.
> - Its results do **not** transfer to UK or German SME lending.
> - It is **not** an IFRS 9 model.
> - Charge-off dates are an observed proxy for default.
>
> The app accepts synthetic inputs only. See [docs/responsible_use.md](docs/responsible_use.md).

## Key results (Measured)

Champion: **LightGBM trained on FY1991–2008, isotonic calibration**. The calibration method was chosen by leave-one-approval-year-out log loss within validation.

| Window | ROC-AUC [95% CI] | Log loss | Brier | Mean PD vs observed |
|---|---|---|---|---|
| Validation FY2009–11 (out-of-fold calibrated; all decisions) | 0.676 [0.664, 0.687] (approval-month block bootstrap; `reports/phase5/validation/bootstrap_intervals.csv`); raw 0.695 | 0.2097 | 0.0531 | 5.76% vs 5.78% |
| Test FY2012–14 (**exploratory**) | 0.607 [0.598, 0.617] | 0.1538 | 0.0346 | 4.84% vs 3.55% |
| Stress FY2015–16 (informational) | 0.607 | 0.1743 | 0.0407 | 4.88% vs 4.24% |

The test outcomes were inspected during an earlier diagnosis, so test results are exploratory and were never used for selection, tuning or calibration. Full tables are in [docs/model_card.md](docs/model_card.md) and [reports/experiments/registry.md](reports/experiments/registry.md).

### What the project found

- **Outcome leakage, found and removed.** `TermInMonths` looks like an approval-time field, but 91% of loans charged off within five years carry a term that is not a whole number of years, against 15–23% of other loans. Alone it scores validation ROC-AUC 0.927. Every run now passes an automatic leakage screen first.
- **Era-coded fields removed.** `CollateralInd` reverses its association with default between eras, and `BusinessAge` changes its coding ([docs/phase2_diagnosis.md](docs/phase2_diagnosis.md)).
- **A moving base rate.** Five-year default rates fall from 22–28% for FY2006–08 approvals to 3.3–4.3% for FY2012–16. Calibration fixes the FY2009–11 level, but later cohorts are over-predicted.
- **Modest ranking power.** The honest inputs are loan attributes known at approval, without borrower financials.
- **Economics drive the decision.** Under the stated illustrative assumptions in `configs/risk.toml`, the SBA guarantee lowers the lender's loss severity. Every declined loan in the validation, test and stress windows is under $100,000 (median $10,000), and for 70–74% of declines the break-even PD is zero, so fixed origination and servicing costs decide them rather than the PD model. This depends entirely on those assumptions (`reports/phase8/decline_size_check.csv`).
- **Bayesian challenger.**
  - State effects are partially pooled, with σ ≈ 0.32 under every prior, and there are no divergences.
  - v1 (Phase 3) reaches R-hat 1.027 under the tight prior. v2 (Phase 5, longer sampling) reaches 1.007 under the default prior and 1.009 under the tight prior, which fails the bulk-ESS rule (396 < 400). The model stays a challenger. The v1 posterior fails the convergence rule (max R-hat 1.022, bulk ESS 201). It was removed from the application bundle in Phase 8 and is kept as research evidence in `models/phase3/` (local, git-ignored) and in the published history, so the app shows no Bayesian interval.
  - Out of time, the posterior predictive interval covers no BusinessType or size-band level (one ProcessingMethod band in validation), so segment-level PDs from this model are not reliable without further work.
  - Its calibrated validation log loss is 0.2132 (v1 and v2), against the champion's 0.2097.

## Architecture

```mermaid
flowchart LR
    subgraph private["Local only (gitignored)"]
        A[SBA 7a CSVs] --> B[De-identify, audit,<br/>labels, sample]
        B --> C[Leakage screen]
        C --> D[Logistic + LightGBM<br/>2 training windows]
        D --> E[Leave-one-year-out<br/>calibration]
        B --> G[PyMC hierarchical<br/>challenger]
        M[(models/)]
    end
    subgraph repo["Published in the repository"]
        F[reports/: metrics, SHAP,<br/>drift, ablation, registry]
        I[Risk engine outputs:<br/>EL, scenarios, decisions]
        J[app/assets: aggregates +<br/>1 model, SHA-256 manifest]
        K[Streamlit app]
    end
    E --> F
    E --> M
    G --> F
    G --> M
    F --> I
    F --> J
    I --> J
    M --> J
    J --> K
```

- **Training is separate from inference.** The app reads only `app/assets/`. That bundle is built by `sme_credit.app_bundle`, which:
  - refuses identifier columns, tables over 5,000 rows, and default rates for groups under 500 loans;
  - records a SHA-256 hash for every file.
- **Model files are checked on load.** The loader refuses a tampered file or mismatched scikit-learn or LightGBM versions.
- More detail, and why there is no FastAPI or Docker: [docs/deployment.md](docs/deployment.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/). Python 3.14 is pinned in `.python-version`, and uv installs it if needed.

```bash
uv sync --locked                                     # install from the lockfile
uv run --locked pytest -q                            # tests (synthetic data + committed bundle)
uv run --locked streamlit run app/streamlit_app.py   # open http://localhost:8501
```

No raw data is needed to run the tests or the app. The optional Bayesian dependencies (PyMC) are needed only to refit the challenger: `uv sync --locked --extra bayes`.

A ten-minute guided tour of the app: [docs/demo_walkthrough.md](docs/demo_walkthrough.md).

## Rebuild from raw data

The raw SBA CSVs are not in the repository. `python -m sme_credit.acquire` downloads them from the official SBA URLs listed in [data/raw/README.md](data/raw/README.md), which also records file sizes and hashes. Prefix every command below with `uv run --locked`.

| Step | Command | Output |
|---|---|---|
| Download, audit, de-identify | `python -m sme_credit.acquire`, `... audit`, `... deidentify` | `data/` (gitignored) |
| Duplicates, labels, sample, reconciliation | `python -m sme_credit.duplicates`, `... labels`, `... sample`, `... reconcile` | `data/` |
| Phase 1 reports and gates | `python -m sme_credit.report`, `... validate` | `reports/phase1/` |
| Phase 2 baseline (superseded) and diagnosis | `python -m sme_credit.baseline.train`, `... baseline.evaluate`, `... baseline.diagnosis` | `reports/phase2*/` |
| Challengers, calibration, evaluation | `python -m sme_credit.modelling.run` | `reports/phase3/`, registry, `models/` |
| Bayesian challenger (needs `--extra bayes`) | `python -m sme_credit.modelling.bayes` | `reports/phase3/bayes/` |
| Severity proxy and risk engine | `python -m sme_credit.risk.proxy`, `... risk.run` | `reports/phase4/` |
| Model card and app bundle | `python -m sme_credit.model_card`, `... app_bundle` | `docs/model_card.md`, `app/assets/` |

Disk space: about 1.1 GB for `data/` (867 MB raw CSVs). The Bayesian fit took about 8 minutes on the development machine (three prior settings, 4 chains each). End-to-end rebuild time has not been measured.

## Repository layout

```
app/                 Streamlit entry point, nine page modules, verified asset bundle
configs/             seeds, windows, features, hyperparameter grids, risk assumptions
data/*/README.md     data provenance (the data itself is never committed)
docs/                methodology, model card, limitations, teaching notes, deployment
reports/             aggregate run outputs (metrics, tables, figures, experiment registry)
src/sme_credit/      library: data pipeline, baseline, modelling, risk engine, app support
tests/               pytest suite (synthetic data, privacy and bundle checks)
.github/workflows/   CI: lint, format, lockfile, requirements export, tests
packages.txt         system package for Streamlit Community Cloud (libgomp1, needed by LightGBM)
requirements.txt     pip-installable pins, exported from uv.lock
```

## Documentation

| Topic | Document |
|---|---|
| Responsible use and evidence labels | [docs/responsible_use.md](docs/responsible_use.md) |
| Methodology, end to end | [docs/methodology.md](docs/methodology.md) |
| Model card (generated from run outputs) | [docs/model_card.md](docs/model_card.md) |
| Experiment registry | [reports/experiments/registry.md](reports/experiments/registry.md) |
| Limitations (full list) | [docs/limitations.md](docs/limitations.md) |
| Data provenance and licence notes | [data/raw/README.md](data/raw/README.md) |
| Data dictionary | [docs/data_dictionary.md](docs/data_dictionary.md), [docs/feature_availability.md](docs/feature_availability.md) |
| Target, exclusions and split design | [docs/modelling_design.md](docs/modelling_design.md) |
| Baseline miscalibration investigation | [docs/phase2_diagnosis.md](docs/phase2_diagnosis.md) |
| Teaching notes (mathematics, step by step) | [docs/phase2_baseline_teaching.md](docs/phase2_baseline_teaching.md), [docs/stage3_teaching.md](docs/stage3_teaching.md) |
| Deployment | [docs/deployment.md](docs/deployment.md) |
| Demonstration walkthrough | [docs/demo_walkthrough.md](docs/demo_walkthrough.md) |
| Project status | [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) |

## Quality checks

CI ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs the following on pushes to `main` and on pull requests:

- Ruff lint and format checks;
- `uv lock --check`;
- a check that `requirements.txt` matches the lockfile;
- the full test suite.

The tests cover:

- target construction and exclusions;
- leakage screening and calibration;
- model files: hash and version checks on load;
- the risk-engine algebra;
- privacy, of both the repository and the app bundle;
- every app page.

## Data and licence

- **Data.** The SBA 7(a) FOIA data is published by the US Small Business Administration at [data.sba.gov](https://data.sba.gov/dataset/7a-504-foia). Licence notes, and what is NOT VERIFIED about them, are in [data/raw/README.md](data/raw/README.md).
- **Privacy.** This repository contains no loan-level records and no borrower identifiers.
- **AI assistance.** The code and documentation were developed with Claude Code, an AI coding tool, under the direction and review of the project owner. See [docs/AI_ASSISTANCE.md](docs/AI_ASSISTANCE.md).
- **Licence.** The code and documentation are released under the [MIT licence](LICENSE). The SBA data is not part of this repository and is not covered by that licence; its terms are described in [data/raw/README.md](data/raw/README.md).

## Not done

- Customer lifetime value.
- A post-2009 interest-rate sensitivity.
- A fairness analysis.
- A Bayesian model that passes every convergence rule under all three priors (the tight prior fails the bulk-ESS rule), and a segment-level fit out of time.
- Out-of-time recalibration. The observed charge-off rate falls after FY2009 while the champion's mean PD stays roughly flat, and no matured out-of-sample cohort exists to refit the calibrator without using the test window. The champion is unchanged and this is documented as a limitation.
