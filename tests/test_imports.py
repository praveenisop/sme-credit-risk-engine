"""Regression: every package module compiles and imports.

Added after a Phase 5 edit left risk/portfolio_run.py with broken indentation that no
other test imported. Importing every module catches syntax and name errors early.
"""

import importlib
import pkgutil

import pytest

import sme_credit


def _modules():
    for m in pkgutil.walk_packages(sme_credit.__path__, "sme_credit."):
        yield m.name


@pytest.mark.parametrize("name", sorted(_modules()))
def test_module_imports(name):
    importlib.import_module(name)
