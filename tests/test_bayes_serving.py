"""Bayesian posteriors: the convergence rule, and what the app bundle ships.

Regression for the Phase 5 defect: the bundled v1 posterior (max R-hat 1.0217, bulk
ESS 200.6) was served with an interval labelled as a credible interval.

Phase 8: the v1 posterior was removed from the application bundle. Its original file
and historical evidence are kept outside the bundle (models/phase3/, reports/phase3/).
The convergence rule itself is still tested, because any future posterior must pass it.
"""

import json
from pathlib import Path

from sme_credit import app_support

ROOT = Path(__file__).resolve().parents[1]


def test_rule_rejects_the_v1_default_prior_diagnostics():
    # The v1 bundled sidecar carried these same diagnostics (checked in Phase 8).
    summary = json.loads((ROOT / "reports/phase3/bayes/summary.json").read_text())
    v1 = summary["prior_sensitivity"]["default"]["diagnostics"]
    assert app_support.bayes_meets_rule(v1) is False  # R-hat 1.0217, bulk ESS 200.6


def test_rule_accepts_the_v2_default_prior_and_rejects_the_tight_prior():
    summary = json.loads((ROOT / "reports/phase5/bayes_v2/summary.json").read_text())
    default = summary["prior_sensitivity"]["default"]["diagnostics"]
    tight = summary["prior_sensitivity"]["tight"]["diagnostics"]
    assert app_support.bayes_meets_rule(default) is True
    assert app_support.bayes_meets_rule(tight) is False  # bulk ESS 396 < 400


def test_missing_or_partial_diagnostics_fail_the_rule():
    assert app_support.bayes_meets_rule({}) is False
    assert (
        app_support.bayes_meets_rule({"max_r_hat": 1.0, "min_ess_bulk": 500}) is False
    )


def test_bundle_ships_no_bayesian_posterior():
    manifest = json.loads((ROOT / "app/assets/manifest.json").read_text())
    # Diagnostic reports (reports/*/bayes*) stay in the bundle as evidence; no posterior
    # model file may be served.
    assert not [
        name
        for name in manifest["files"]
        if name.endswith((".joblib", ".json")) and "bayes" in Path(name).name.lower()
    ]
    assert not hasattr(app_support.Bundle, "bayes")
