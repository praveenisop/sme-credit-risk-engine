"""Single-feature leakage screen, run before every experiment.

Why: in Stage 3 a LightGBM challenger reached validation ROC-AUC 0.95 against 0.77
for logistic regression. The cause was ``TermInMonths``: 91% of defaulted loans carry
a term that is not a whole number of years, against 15-23% of other loans, so the
recorded term appears to be revised after default. A flexible model can read the
outcome from such a field; a linear model only partly can.

The screen fits one small LightGBM per feature on the training rows and scores the
validation rows. Approval-time application fields in SME lending rarely separate
defaults this well on their own, so a single-feature ROC-AUC above ``limit`` is
treated as evidence of outcome leakage and stops the run. The limit is a stated
judgement (an Assumption), not a statistical law; flagged features must be
investigated, not tuned around.
"""

from __future__ import annotations

import lightgbm as lgb
import pandas as pd

from sme_credit.baseline.features import UNKNOWN, prepare_frame, schema_from_config
from sme_credit.baseline.metrics import roc_auc

DEFAULT_LIMIT = 0.80


class LeakageError(RuntimeError):
    pass


def _one_feature_frame(
    raw: pd.DataFrame, col: str, cats: list[str] | None
) -> pd.DataFrame:
    if cats is None:
        return raw[[col]].astype(float)
    values = raw[col].fillna(UNKNOWN).astype(str)
    return pd.DataFrame(
        {col: pd.Categorical(values.where(values.isin(cats)), categories=cats)}
    )


def screen(
    train: pd.DataFrame,
    valid: pd.DataFrame,
    features: dict[str, list[str]],
    *,
    seed: int = 42,
    n_jobs: int = 4,
) -> pd.DataFrame:
    """Validation ROC-AUC of a one-feature model, for every feature."""
    schema = schema_from_config(features)
    tr = prepare_frame(train, schema)
    va = prepare_frame(valid, schema)
    y_tr, y_va = train["y"].to_numpy(), valid["y"].to_numpy()
    rows = []
    for col in schema.columns:
        cats = None
        if col in schema.categorical:
            cats = sorted(tr[col].fillna(UNKNOWN).astype(str).unique().tolist())
        model = lgb.LGBMClassifier(
            n_estimators=100,
            num_leaves=31,
            min_child_samples=200,
            random_state=seed,
            deterministic=True,
            force_row_wise=True,
            n_jobs=n_jobs,
            verbose=-1,
        )
        model.fit(_one_feature_frame(tr, col, cats), y_tr)
        p = model.predict_proba(_one_feature_frame(va, col, cats))[:, 1]
        rows.append({"feature": col, "validation_roc_auc": roc_auc(y_va, p)})
    return pd.DataFrame(rows)


def enforce(result: pd.DataFrame, limit: float = DEFAULT_LIMIT) -> None:
    flagged = result[result["validation_roc_auc"] > limit]
    if len(flagged):
        detail = ", ".join(
            f"{r.feature} ({r.validation_roc_auc:.3f})" for r in flagged.itertuples()
        )
        raise LeakageError(f"single-feature ROC-AUC above {limit}: {detail}")


def term_roundness_by_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Evidence: share of terms that are not whole years, by window and outcome."""
    flag = (df["TermInMonths"].to_numpy() % 12) != 0
    frame = pd.DataFrame(
        {
            "window": df["window"].astype(str).to_numpy(),
            "defaulted": df["y"].to_numpy(),
            "non_whole_year_term": flag,
        }
    )
    out = (
        frame.groupby(["window", "defaulted"])["non_whole_year_term"]
        .agg(["size", "mean"])
        .reset_index()
    )
    return out.rename(columns={"size": "rows", "mean": "share_non_whole_year"})


__all__ = [
    "screen",
    "enforce",
    "term_roundness_by_outcome",
    "LeakageError",
    "DEFAULT_LIMIT",
]
