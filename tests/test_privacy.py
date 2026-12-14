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
    "secrets/api_key.txt",
    "server.key",
    "cert.pem",
    ".env",
    ".env.production",
    ".streamlit/secrets.toml",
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


def test_no_model_artefacts_or_secrets_are_tracked():
    result = _git("ls-files")
    assert result.returncode == 0, result.stderr
    forbidden_suffixes = (".joblib", ".pkl", ".pem", ".key", ".env")
    offenders = [
        f
        for f in result.stdout.splitlines()
        if f.endswith(forbidden_suffixes) or f.startswith("secrets/")
    ]
    assert offenders == [], f"sensitive files are tracked: {offenders}"


def test_data_directories_exist_for_configured_paths():
    cfg = load_config()
    for path in (cfg.paths.raw_data, cfg.paths.interim_data, cfg.paths.processed_data):
        assert Path(path).is_dir(), f"configured data folder is missing: {path}"
