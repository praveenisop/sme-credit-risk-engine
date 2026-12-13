"""Smoke test: confirms the package imports and the environment works.

This is not a modelling test. It only checks the setup, so that later tests
have a known-good baseline to build on.
"""

import sme_credit


def test_package_imports_and_has_version():
    assert sme_credit.__version__ == "0.1.0"
