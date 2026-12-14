"""Build the deployable app bundle: aggregate tables plus model artifacts.

    uv run --locked python -m sme_credit.app_bundle

The public app reads ONLY app/assets/. Every file copied here is an aggregate (counts,
rates, metrics, coefficients) or a fitted model; no loan-level rows and no borrower
identifiers. ``check_privacy`` enforces this before anything is written, and the
manifest records the SHA-256 of every bundled file.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd

from sme_credit.disclosure import small_cell_violations
from sme_credit.modelling.artifacts import sha256_file, versions

# (source relative to repo root, destination relative to app/assets)
TABLES = [
    "reports/experiments/registry.json",
    "reports/phase3/results.json",
    "reports/phase3/candidates.csv",
    "reports/phase3/by_year.csv",
    "reports/phase3/segments.csv",
    "reports/phase3/reliability.csv",
    "reports/phase3/drift_score.csv",
    "reports/phase3/drift_features.csv",
    "reports/phase3/explanations_global.csv",
    "reports/phase3/ablation.csv",
    "reports/phase3/leakage_screen.csv",
    "reports/phase3/term_roundness_by_outcome.csv",
    "reports/phase3/bayes/summary.json",
    "reports/phase3/bayes/state_effects.csv",
    "reports/phase3/bayes/coefficients.csv",
    "reports/phase3/bayes/posterior_predictive_counts.csv",
    "reports/phase4/severity_proxy.json",
    "reports/phase4/severity_by_cohort.csv",
    "reports/phase4/el_backtest_by_cohort.csv",
    "reports/phase4/scenarios.csv",
    "reports/phase4/sensitivity_grid.csv",
    "reports/phase4/decision_analysis.csv",
    "reports/phase4/summary.json",
    "configs/risk.toml",
    "docs/model_card.md",
    "docs/responsible_use.md",
    "docs/limitations.md",
]
# Column names that would indicate loan-level or identifying content.
FORBIDDEN_COLUMNS = {
    "source_row",
    "source_file",
    "BorrName",
    "BorrStreet",
    "BorrCity",
    "BorrZip",
    "FranchiseName",
    "BankName",
    "BankStreet",
    "LocationID",
    "p_hat",
    "y",
}
MAX_ROWS = 5_000  # aggregates are small; a large table is a red flag


def check_privacy(path: Path) -> None:
    if path.suffix != ".csv":
        return
    df = pd.read_csv(path, nrows=MAX_ROWS + 1)
    bad = FORBIDDEN_COLUMNS & set(df.columns)
    if bad:
        raise ValueError(f"{path}: forbidden columns {sorted(bad)}")
    if len(df) > MAX_ROWS:
        raise ValueError(f"{path}: more than {MAX_ROWS} rows; not an aggregate")
    small = small_cell_violations(df)
    if small:
        raise ValueError(f"{path}: small-cell disclosure: {small}")


def build(root: Path, dest: Path) -> dict:
    results = json.loads(
        (root / "reports/phase3/results.json").read_text(encoding="utf-8")
    )
    champion = results["champion"]
    models = [
        f"models/phase3/{champion}.joblib",
        "models/phase3/bayes_hierarchical_primary.joblib",
    ]

    sources = [root / t for t in TABLES]
    missing = [str(s) for s in sources if not s.exists()]
    if missing:
        raise FileNotFoundError(f"run the pipeline first; missing: {missing}")
    for s in sources:
        check_privacy(s)

    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    files = {}
    for rel in TABLES + models + [m.replace(".joblib", ".json") for m in models]:
        src = root / rel
        if not src.exists():
            continue
        target = dest / Path(rel).name if rel.startswith("models/") else dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, target)
        files[str(target.relative_to(dest))] = sha256_file(target)
    manifest = {"champion": champion, "versions": versions(), "files": files}
    (dest / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    root = Path(".")
    manifest = build(root, root / "app" / "assets")
    print(f"bundled {len(manifest['files'])} files; champion {manifest['champion']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
