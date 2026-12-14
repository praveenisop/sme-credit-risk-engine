# Deployment

The application is a Streamlit app (`app/streamlit_app.py`) that reads only the aggregate bundle in `app/assets/`. Deployment needs no database, no API server and no raw data.

## Architecture

```mermaid
flowchart LR
    subgraph Offline["Offline pipeline (local machine, raw data never leaves it)"]
        A[SBA 7a CSVs<br/>data/raw, gitignored] --> B[deidentify / labels / sample<br/>Phase 1]
        B --> C[modelling sample<br/>data/processed, gitignored]
        C --> D[sme_credit.modelling.run<br/>leakage screen, grids, calibration,<br/>evaluation, SHAP, drift, ablation]
        C --> E[sme_credit.modelling.bayes<br/>PyMC hierarchical challenger]
        C --> F[sme_credit.risk.proxy and risk.run<br/>severity proxy, EL back-test, decisions]
        D --> G[(models/phase3<br/>gitignored)]
        D --> H[reports/phase3<br/>aggregates]
        E --> H
        F --> I[reports/phase4<br/>aggregates]
        G & H & I --> J[sme_credit.app_bundle<br/>privacy check + SHA-256 manifest]
    end
    J --> K[app/assets<br/>committed, aggregates and models only]
    K --> L[Streamlit app<br/>app/streamlit_app.py]
    L --> M[Streamlit Community Cloud]
    N[GitHub Actions CI<br/>ruff, lock, pytest incl. headless app tests] -.checks.-> K
```

Why no FastAPI: the app is the only consumer of the model, scoring is a few milliseconds in-process, and a second service would add hosting, authentication and versioning work without a user. If another system needed PD scores, `sme_credit.app_support.explain_one` is the function an API would wrap.

Why no Docker: Streamlit Community Cloud builds the environment from the repository's dependency file, so a container adds nothing there. For another host, `uv sync --locked` plus `uv run --locked streamlit run app/streamlit_app.py` reproduces the environment from the lockfile.

## Reproduce locally

```bash
uv sync --locked                                       # environment (Python from .python-version)
uv run --locked pytest -q                              # tests (synthetic data + committed bundle)
uv run --locked streamlit run app/streamlit_app.py     # app at http://localhost:8501
```

Rebuilding the models needs the raw SBA files (see `data/raw/README.md`) and runs in this order:

```bash
uv run --locked python -m sme_credit.modelling.run                    # grids, calibration, evaluation (run time not benchmarked)
uv run --locked --extra bayes python -m sme_credit.modelling.bayes    # PyMC challenger (about 8 min on the development machine)
uv run --locked python -m sme_credit.risk.proxy                       # severity proxy
uv run --locked python -m sme_credit.risk.run                         # EL back-test, decisions
uv run --locked python -m sme_credit.model_card                       # regenerate docs/model_card.md
uv run --locked python -m sme_credit.app_bundle                       # refresh app/assets
```

## Deploy to Streamlit Community Cloud (needs your accounts)

These steps need your GitHub and Streamlit accounts, so they are not automated here.

1. Push the repository to GitHub (public or private). Check first that `git ls-files data` lists only README files and that `app/assets/` contains only the files in its `manifest.json`. `uv run --locked pytest -q` checks both.
2. At share.streamlit.io choose **Create app**, select the repository and branch, and set the main file path to `app/streamlit_app.py`.
3. Under **Advanced settings**, choose Python **3.14** (the version in `.python-version`, used to build the models). Community Cloud defaults to 3.12. Measured locally: the app also runs on Python 3.12 with the same pinned packages, and a fixed synthetic borrower gets identical PDs and Bayesian intervals on 3.12 and 3.14. Python 3.13 was not tested. The models check their scikit-learn and LightGBM versions on load; the Python version is not checked.
4. No secrets are required. `packages.txt` installs `libgomp1`, the OpenMP runtime that LightGBM links against.
5. After the first deploy, open every page. A bundle hash mismatch or a library-version mismatch stops the app at start-up with a message giving the reason, instead of showing wrong numbers.

**Dependency files.** Streamlit's documentation lists the files Community Cloud looks for in priority order: `uv.lock`, `Pipfile`, `environment.yml`, `requirements.txt`, `pyproject.toml`. It uses the first one it finds (docs.streamlit.io, "App dependencies for your Community Cloud app", read 2026-12-14). **The deployed app is therefore built from `uv.lock`.** The lockfile also records the dev tools (pytest, Ruff). That page does not say whether Community Cloud installs them; the app does not import them either way. The optional PyMC extra is not needed by the app.

`requirements.txt` is kept for hosts that use pip. It holds the same pinned versions without dev tools. Measured locally: `uv pip install -r requirements.txt` into fresh Python 3.14 and 3.12 environments renders every app page without errors. CI fails if it drifts from `uv.lock`. After any dependency change, regenerate it with:

```bash
uv export --locked --no-dev --no-hashes --no-header --format requirements-txt -o requirements.txt
```

## Operations

- **Logging**: the app logs bundle verification and model loading to standard output (visible in the Community Cloud logs).
- **Errors**: invalid borrower inputs show a validation message; a corrupt or mismatched bundle stops the app with an explanation.
- **Artifact versioning**: each model has a JSON sidecar with its SHA-256, training window, parameters, calibration, data and config hashes, and library versions. The experiment registry (`reports/experiments/registry.json`) is the authoritative list of experiments and their status.
- **Updating the model**: rerun the pipeline, review `reports/experiments/registry.md`, rebuild the bundle, run the tests, then commit `app/assets/` together with the reports.
