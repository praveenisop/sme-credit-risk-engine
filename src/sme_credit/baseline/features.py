"""Feature schema and preprocessing for the baseline model.

The same functions run in training and in inference, so the two cannot disagree:
- `prepare_frame` checks columns, cleans blanks and rejects impossible values;
- `build_preprocessor` is a fitted scikit-learn transformer (fit on training data only).

Missing values: numeric blanks are imputed with the training median, and categorical
blanks become the explicit level "unknown". Unseen categories at inference are encoded
as all zeros (the dropped reference level). Both cases are counted, not hidden.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from sme_credit.dataset import FORBIDDEN_IN_SAMPLE

UNKNOWN = "unknown"


@dataclass(frozen=True)
class FeatureSchema:
    numeric: tuple[str, ...]
    log_numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    def __post_init__(self) -> None:
        cols = [*self.numeric, *self.categorical]
        if len(set(cols)) != len(cols):
            raise ValueError("a feature appears more than once in the schema")
        if not set(self.log_numeric) <= set(self.numeric):
            raise ValueError("log_numeric must be a subset of numeric")
        leaked = sorted(set(cols) & FORBIDDEN_IN_SAMPLE)
        if leaked:
            raise ValueError(
                f"forbidden (outcome, post-approval or personal) fields: {leaked}"
            )

    @property
    def columns(self) -> list[str]:
        return [*self.numeric, *self.categorical]

    def to_dict(self) -> dict[str, list[str]]:
        return {
            "numeric": list(self.numeric),
            "log_numeric": list(self.log_numeric),
            "categorical": list(self.categorical),
        }


def schema_from_config(features: Mapping[str, list[str]]) -> FeatureSchema:
    return FeatureSchema(
        numeric=tuple(features["numeric"]),
        log_numeric=tuple(features["log_numeric"]),
        categorical=tuple(features["categorical"]),
    )


def _clean_categorical(values: pd.Series) -> pd.Series:
    text = values.astype(object)
    blank = text.isna() | (text.astype(str).str.strip() == "")
    cleaned = text.astype(str).str.strip().astype(object)
    return cleaned.mask(blank, np.nan)


def prepare_frame(df: pd.DataFrame, schema: FeatureSchema) -> pd.DataFrame:
    """Select and clean the schema columns. Extra columns are ignored, never used.

    Raises ValueError for a missing column, a non-finite amount or a negative amount.
    """
    missing = [c for c in schema.columns if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    out = pd.DataFrame(index=df.index)
    for c in schema.numeric:
        values = pd.to_numeric(df[c], errors="coerce").astype("float64")
        finite = values.dropna()
        if not np.isfinite(finite.to_numpy()).all():
            raise ValueError(f"non-finite value in {c}")
        if c in schema.log_numeric and (finite < 0).any():
            raise ValueError(f"negative amount in {c}; log transform is undefined")
        out[c] = values
    for c in schema.categorical:
        out[c] = _clean_categorical(df[c])
    return out


def build_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    transformers: list[tuple[str, Pipeline, list[str]]] = []
    if schema.log_numeric:
        transformers.append(
            (
                "log_amounts",
                Pipeline(
                    [
                        (
                            "log1p",
                            FunctionTransformer(
                                np.log1p, feature_names_out="one-to-one"
                            ),
                        ),
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(schema.log_numeric),
            )
        )
    raw = [c for c in schema.numeric if c not in schema.log_numeric]
    if raw:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    [
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                raw,
            )
        )
    transformers.append(
        (
            "categorical",
            Pipeline(
                [
                    ("impute", SimpleImputer(strategy="constant", fill_value=UNKNOWN)),
                    # drop="first" keeps the design full rank with an intercept.
                    # handle_unknown="ignore" encodes an unseen level as all zeros.
                    (
                        "onehot",
                        OneHotEncoder(handle_unknown="ignore", drop="first"),
                    ),
                ]
            ),
            list(schema.categorical),
        )
    )
    return ColumnTransformer(
        transformers, remainder="drop", verbose_feature_names_out=True
    )
