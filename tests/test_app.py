"""App tests: every page renders without exceptions; input validation; bundle integrity.

They use the committed aggregate bundle in app/assets/ (no loan-level data).
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "app" / "assets"
pytestmark = pytest.mark.skipif(
    not (ASSETS / "manifest.json").exists(), reason="app bundle not built"
)

PAGES = [
    "overview",
    "models",
    "calibration",
    "explain",
    "predict",
    "el_calculator",
    "portfolio",
    "monitoring",
    "docs",
    # Phase 5 pages
    "validation",
    "survival",
    "bayes_diag",
    "stress",
    "governance",
]


def _render_page(module_name: str, root: str) -> None:
    # AppTest.from_function runs only this function's source: no module globals,
    # so everything it needs is imported here or passed in.
    import importlib
    import sys
    from pathlib import Path

    base = Path(root)
    for p in (str(base / "app"), str(base / "src")):
        if p not in sys.path:
            sys.path.insert(0, p)
    from sme_credit.app_support import Bundle

    importlib.import_module(f"views.{module_name}").render(
        Bundle(base / "app" / "assets")
    )


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_without_exception(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(
        _render_page, args=(page, str(ROOT)), default_timeout=120
    )
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_prediction_form_produces_a_probability():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_function(
        _render_page, args=("predict", str(ROOT)), default_timeout=120
    )
    at.run()
    at.button[0].click().run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Calibrated 5-year PD" in labels
    value = next(m.value for m in at.metric if m.label == "Calibrated 5-year PD")
    assert 0 < float(value.rstrip("%")) < 100


def test_entry_point_runs():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app" / "streamlit_app.py"), default_timeout=120)
    at.run()
    assert not at.exception


def test_bundle_rejects_tampered_files(tmp_path):
    from sme_credit.app_support import Bundle, BundleError

    copy = tmp_path / "assets"
    shutil.copytree(ASSETS, copy)
    Bundle(copy)  # intact copy loads
    target = copy / "reports/phase3/by_year.csv"
    target.write_text(target.read_text() + "\n")
    with pytest.raises(BundleError, match="changed"):
        Bundle(copy)


def test_app_reports_library_version_mismatch_at_startup(tmp_path):
    # A model saved under another LightGBM version must stop the app with its
    # reason (an error message), not crash later inside a page.
    import json

    from streamlit.testing.v1 import AppTest

    from sme_credit.modelling.artifacts import sha256_file

    app = tmp_path / "app"
    shutil.copytree(ROOT / "app", app, ignore=shutil.ignore_patterns("__pycache__"))
    (tmp_path / "src").symlink_to(ROOT / "src")
    sidecar = app / "assets" / "lightgbm_full.json"
    meta = json.loads(sidecar.read_text())
    meta["versions"]["lightgbm"] = "0.0.0"
    sidecar.write_text(json.dumps(meta))
    manifest_path = app / "assets" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["files"]["lightgbm_full.json"] = sha256_file(sidecar)
    manifest_path.write_text(json.dumps(manifest))

    import streamlit as st

    st.cache_resource.clear()  # get_bundle is cached per process by its source
    at = AppTest.from_file(str(app / "streamlit_app.py"), default_timeout=120)
    at.run()
    st.cache_resource.clear()
    assert not at.exception
    assert any("lightgbm" in e.value.lower() for e in at.error), [
        e.value for e in at.error
    ]


def test_bundle_contains_no_loan_level_tables():
    from sme_credit.app_bundle import check_privacy

    for path in ASSETS.rglob("*.csv"):
        check_privacy(path)


def test_borrower_inputs_are_validated_and_scored():
    from sme_credit.app_support import Bundle, borrower_frame, explain_one, option_lists

    bundle = Bundle(ASSETS)
    payload, _ = bundle.champion
    model = payload["model"]
    opts = option_lists(model)
    inputs = {c: v[0] for c, v in opts.items()}
    inputs.update(GrossApproval=100_000.0, SBAGuaranteedApproval=75_000.0)
    out = explain_one(payload, borrower_frame(inputs, model))
    assert 0 < out["pd_calibrated"] < 1
    raw_logit = np.log(out["pd_raw"] / (1 - out["pd_raw"]))
    assert out["base_log_odds"] + out["contributions"].sum() == pytest.approx(
        raw_logit, abs=1e-6
    )
    with pytest.raises(ValueError, match="exceed"):
        borrower_frame({**inputs, "SBAGuaranteedApproval": 200_000.0}, model)
    with pytest.raises(ValueError, match="non-negative"):
        borrower_frame({**inputs, "GrossApproval": -1.0}, model)
    with pytest.raises(ValueError, match="missing"):
        borrower_frame({"GrossApproval": 1.0}, model)


def _large_objects(obj, path="payload", depth=0, seen=None):
    """Yield pandas objects and arrays big enough to be row-level data."""
    import pandas as pd

    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 6:
        return
    seen.add(id(obj))
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        yield path, type(obj).__name__
    elif isinstance(obj, np.ndarray):
        if obj.ndim and obj.shape[0] > 5000:
            yield path, obj.shape
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _large_objects(v, f"{path}[{k!r}]", depth + 1, seen)
    elif isinstance(obj, (list, tuple)):
        if len(obj) > 5000:
            yield path, len(obj)
    elif hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            yield from _large_objects(v, f"{path}.{k}", depth + 1, seen)


def test_bundled_models_hold_parameters_not_loan_rows():
    # Backs the audited exception in tests/test_privacy.py: the app's model
    # files may be published only because they contain no loan-level data.
    import joblib

    for name in ("lightgbm_full.joblib",):
        found = list(_large_objects(joblib.load(ASSETS / name)))
        assert found == [], f"{name}: {found}"
