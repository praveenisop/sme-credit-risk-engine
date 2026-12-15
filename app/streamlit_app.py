"""SME Credit Risk Intelligence Engine: Streamlit entry point.

    uv run --locked streamlit run app/streamlit_app.py

Reads only the aggregate bundle in app/assets/. No borrower-level data is loaded.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import streamlit as st

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
for p in (str(APP_DIR), str(ROOT / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from views import (  # noqa: E402
    bayes_diag,
    calibration,
    docs,
    el_calculator,
    explain,
    governance,
    models,
    monitoring,
    overview,
    portfolio,
    predict,
    stress,
    survival,
    validation,
)
from views.common import sidebar_notice  # noqa: E402

from sme_credit.app_support import Bundle, BundleError  # noqa: E402

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
st.set_page_config(
    page_title="SME Credit Risk Intelligence Engine", page_icon="📊", layout="wide"
)


@st.cache_resource(show_spinner="Verifying model bundle…")
def get_bundle() -> Bundle:
    bundle = Bundle(APP_DIR / "assets")
    # Load the served model now, so a hash or library-version mismatch is reported at
    # start-up with its reason instead of failing later inside a page.
    _ = bundle.champion
    return bundle


def main() -> None:
    try:
        bundle = get_bundle()
    except (BundleError, RuntimeError) as exc:
        st.error(f"The model bundle could not be loaded: {exc}")
        st.stop()

    def page(module, title, icon, default=False):
        return st.Page(
            lambda: module.render(bundle),
            title=title,
            icon=icon,
            url_path=module.__name__.split(".")[-1],
            default=default,
        )

    nav = st.navigation(
        {
            "Overview": [page(overview, "Executive dashboard", "📈", default=True)],
            "Models": [
                page(models, "Model comparison", "🏁"),
                page(calibration, "Calibration", "🎯"),
                page(explain, "Explainability", "🔍"),
                page(survival, "Survival & competing risks", "⏳"),
                page(bayes_diag, "Bayesian diagnostics", "🎲"),
            ],
            "Decisions": [
                page(predict, "PD prediction", "🧮"),
                page(el_calculator, "Expected-loss calculator", "💷"),
                page(portfolio, "Portfolio & cohorts", "🗂️"),
                page(stress, "Portfolio stress & economics", "🌡️"),
            ],
            "Governance": [
                page(validation, "Internal validation", "✅"),
                page(monitoring, "Model monitoring", "🛰️"),
                page(governance, "Alerts & governance", "🚦"),
                page(docs, "Documentation & limitations", "📄"),
            ],
        }
    )
    sidebar_notice()
    nav.run()


main()
