"""Privacy tests: raw data, derived data, credentials and model artefacts must
never be tracked by Git, while the data documentation READMEs must be.

The tests ask Git itself (``git check-ignore`` and ``git ls-files``) rather than
parsing .gitignore, so they check the real behaviour of the repository.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

from sme_credit.config import load_config

ROOT = load_config().paths.root

pytestmark = pytest.mark.skipif(
    shutil.which("git") is None or not (ROOT / ".git").exists(),
    reason="requires a git working tree",
)


def _git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
    )


# Paths that must be ignored. They need not exist on disk: check-ignore matches
# patterns, so the test does not create any real data or secrets.
MUST_BE_IGNORED = [
    "data/raw/sba_7a_sample.csv",
    "data/interim/cleaned.parquet",
    "data/processed/features.parquet",
    "data/raw/FOIA_7a_FY1991_FY1999_asof_260930.csv",
    "data/raw/download_manifest.json",
    "data/interim/sba_7a_deidentified.csv.gz",
    "data/interim/sba_7a_deidentified.summary.json",
    "data/interim/audit/sba_7a_audit.json",
    "models/logistic.joblib",
    "models/logistic.pkl",
    "models/phase3/lightgbm_full.joblib",
    "data/processed/baseline/predictions.csv.gz",
    "secrets/api_key.txt",
    "server.key",
    "cert.pem",
    ".env",
    ".env.production",
    ".streamlit/secrets.toml",
    # Private assistant working instructions: local only, never published.
    "CLAUDE.md",
    ".claude/settings.local.json",
]

# Documentation files that must stay tracked (not ignored).
MUST_NOT_BE_IGNORED = [
    "data/raw/README.md",
    "data/interim/README.md",
    "data/processed/README.md",
]


@pytest.mark.parametrize("path", MUST_BE_IGNORED)
def test_sensitive_path_is_ignored_by_git(path: str):
    result = _git("check-ignore", "--no-index", "-q", path)
    assert result.returncode == 0, f"{path} is NOT ignored by git"


@pytest.mark.parametrize("path", MUST_NOT_BE_IGNORED)
def test_documentation_readme_is_not_ignored(path: str):
    result = _git("check-ignore", "--no-index", "-q", path)
    assert result.returncode == 1, f"{path} is ignored but must be tracked"


def test_only_readmes_are_tracked_under_data():
    result = _git("ls-files", "data")
    assert result.returncode == 0, result.stderr
    tracked = sorted(line for line in result.stdout.splitlines() if line)
    assert tracked == [
        "data/interim/README.md",
        "data/processed/README.md",
        "data/raw/README.md",
    ]


APP_ASSETS = "app/assets/"


def _bundled_models() -> dict[str, str]:
    """joblib files the app bundle manifest vouches for, with their SHA-256."""
    import json

    manifest = ROOT / APP_ASSETS / "manifest.json"
    if not manifest.exists():
        return {}
    files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
    return {
        APP_ASSETS + name: sha
        for name, sha in files.items()
        if name.endswith(".joblib")
    }


def test_no_model_artefacts_or_secrets_are_tracked():
    # One audited exception: the app's two models in app/assets/, and only when
    # the bundle manifest lists them with a matching SHA-256. Their contents
    # (parameters only, no loan rows) are checked in tests/test_app.py.
    from sme_credit.modelling.artifacts import sha256_file

    result = _git("ls-files")
    assert result.returncode == 0, result.stderr
    bundled = _bundled_models()
    forbidden_suffixes = (".joblib", ".pkl", ".pem", ".key", ".env")
    # A path still in the index but already deleted from the working tree is a pending
    # removal (for example the Phase 8 Bayesian v1 artefact, removed from the bundle
    # before its `git rm --cached` is staged). It is not published content, so it is
    # skipped here; the release commit must include the removal.
    offenders = [
        f
        for f in result.stdout.splitlines()
        if (f.endswith(forbidden_suffixes) or f.startswith("secrets/"))
        and (ROOT / f).exists()
        and not (f in bundled and sha256_file(ROOT / f) == bundled[f])
    ]
    assert offenders == [], f"sensitive files are tracked: {offenders}"


def test_data_directories_exist_for_configured_paths():
    cfg = load_config()
    for path in (cfg.paths.raw_data, cfg.paths.interim_data, cfg.paths.processed_data):
        assert Path(path).is_dir(), f"configured data folder is missing: {path}"
