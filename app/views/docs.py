"""Documentation: responsible use, limitations and the model card (all bundled)."""

from __future__ import annotations

import streamlit as st

from views.common import limitations_box

TABS = {
    "Responsible use": "docs/responsible_use.md",
    "Model card": "docs/model_card.md",
    "Limitations (full list)": "docs/limitations.md",
    "Validation report": "docs/validation_report.md",
}


def render(bundle) -> None:
    st.title("Documentation & limitations")
    limitations_box()
    for tab, rel in zip(st.tabs(list(TABS)), TABS.values(), strict=True):
        with tab:
            if bundle.has(rel):
                # Relative links between docs do not resolve inside the app.
                st.markdown((bundle.path / rel).read_text(encoding="utf-8"))
            else:
                st.warning(f"{rel} is not in the app bundle.")
    with st.expander("Bundle manifest (file hashes and library versions)"):
        st.json(bundle.manifest)
