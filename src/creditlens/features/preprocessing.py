"""Column typing and the sklearn preprocessing / full model pipelines."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from creditlens.features.engineering import FeatureEngineer, add_engineered_features

MISSING_CATEGORY = "MISSING"


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    """Cast categorical columns to plain object dtype with np.nan for missing values."""
    X = pd.DataFrame(X)
    return X.astype(object).where(X.notna(), np.nan)


def is_categorical(series: pd.Series) -> bool:
    """True for string/object/category columns."""
    return (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
        or isinstance(series.dtype, pd.CategoricalDtype)
    )


def infer_columns(
    df: pd.DataFrame, exclude: list[str] | None = None, engineered: bool = True
) -> tuple[list[str], list[str]]:
    """Split columns (after engineering) into numeric and categorical lists."""
    sample = add_engineered_features(df.head(1000)) if engineered else df.head(1000)
    exclude_set = set(exclude or [])
    num_cols, cat_cols = [], []
    for col in sample.columns:
        if col in exclude_set:
            continue
        if is_categorical(sample[col]):
            cat_cols.append(col)
        elif pd.api.types.is_numeric_dtype(sample[col]) or pd.api.types.is_bool_dtype(sample[col]):
            num_cols.append(col)
    return num_cols, cat_cols


def build_preprocessor(num_cols: list[str], cat_cols: list[str], scale: bool) -> ColumnTransformer:
    """Impute (+indicators) and optionally scale numerics; impute + one-hot categoricals."""
    num_steps: list = [("impute", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("to_object", FunctionTransformer(_as_object, feature_names_out="one-to-one")),
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING_CATEGORY)),
        (
            "ohe",
            OneHotEncoder(
                handle_unknown="infrequent_if_exist", min_frequency=0.01, sparse_output=False
            ),
        ),
    ]
    transformers = [("num", Pipeline(num_steps), num_cols)]
    if cat_cols:
        transformers.append(("cat", Pipeline(cat_steps), cat_cols))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def build_full_pipeline(model, num_cols: list[str], cat_cols: list[str], scale: bool) -> Pipeline:
    """Chain engineering -> preprocessing -> model into one Pipeline."""
    return Pipeline(
        [
            ("engineer", FeatureEngineer()),
            ("preprocess", build_preprocessor(num_cols, cat_cols, scale)),
            ("model", model),
        ]
    )


def readable_feature_name(name: str, cat_cols: list[str] | None = None) -> str:
    """Strip ColumnTransformer prefixes and label one-hot columns as COL=value."""
    for prefix in ("num__", "cat__"):
        if name.startswith(prefix):
            name = name[len(prefix) :]
            if prefix == "cat__" and cat_cols:
                for col in sorted(cat_cols, key=len, reverse=True):
                    if name.startswith(col + "_"):
                        return f"{col}={name[len(col) + 1 :]}"
            break
    if name.startswith("missingindicator_"):
        return f"{name[len('missingindicator_'):]} is missing"
    return name


def raw_column_for(name: str, cat_cols: list[str]) -> str:
    """Map a transformed feature name back to the column that produced it (pre-OHE)."""
    readable = readable_feature_name(name, cat_cols)
    if readable.endswith(" is missing"):
        return readable[: -len(" is missing")]
    return readable.split("=", 1)[0]
