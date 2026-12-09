"""Domain feature engineering shared by training and serving (pure, vectorised)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

DAYS_EMPLOYED_ANOMALY = 365243
DAYS_PER_YEAR = 365.25
EXT_SOURCES = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]

# engineered feature -> the raw input columns it needs
ENGINEERED_INPUTS: dict[str, list[str]] = {
    "DAYS_EMPLOYED_ANOM": ["DAYS_EMPLOYED"],
    "CREDIT_INCOME_RATIO": ["AMT_CREDIT", "AMT_INCOME_TOTAL"],
    "ANNUITY_INCOME_RATIO": ["AMT_ANNUITY", "AMT_INCOME_TOTAL"],
    "CREDIT_TERM": ["AMT_ANNUITY", "AMT_CREDIT"],
    "GOODS_CREDIT_RATIO": ["AMT_GOODS_PRICE", "AMT_CREDIT"],
    "AGE_YEARS": ["DAYS_BIRTH"],
    "EMPLOYED_TO_AGE": ["DAYS_EMPLOYED", "DAYS_BIRTH"],
    "EXT_SOURCE_MEAN": EXT_SOURCES,
    "EXT_SOURCE_STD": EXT_SOURCES,
    "EXT_SOURCE_MIN": EXT_SOURCES,
    "EXT_SOURCE_PROD": EXT_SOURCES,
}


def safe_divide(num: pd.Series, den: pd.Series) -> pd.Series:
    """Element-wise division where a zero/NaN denominator gives NaN, never inf."""
    num = pd.to_numeric(num, errors="coerce").astype("float64")
    den = pd.to_numeric(den, errors="coerce").astype("float64")
    out = num / den.where(den != 0)
    return out.replace([np.inf, -np.inf], np.nan)


def fix_days_employed(df: pd.DataFrame) -> pd.DataFrame:
    """Replace the 365243 sentinel in DAYS_EMPLOYED with NaN and add a flag column."""
    if "DAYS_EMPLOYED" not in df.columns:
        return df
    out = df.copy()
    anom = out["DAYS_EMPLOYED"] == DAYS_EMPLOYED_ANOMALY
    out["DAYS_EMPLOYED_ANOM"] = anom.astype("int8")
    out["DAYS_EMPLOYED"] = out["DAYS_EMPLOYED"].astype("float64").mask(anom)
    return out


def _ext_source_features(ext: pd.DataFrame) -> dict[str, pd.Series]:
    """Nan-aware summary statistics across the available EXT_SOURCE columns."""
    ext = ext.astype("float64")
    n_avail = ext.notna().sum(axis=1)
    prod = ext.fillna(1.0).prod(axis=1).where(n_avail > 0)
    return {
        "EXT_SOURCE_MEAN": ext.mean(axis=1, skipna=True),
        "EXT_SOURCE_STD": ext.std(axis=1, skipna=True, ddof=0).where(n_avail > 0),
        "EXT_SOURCE_MIN": ext.min(axis=1, skipna=True),
        "EXT_SOURCE_PROD": prod,
    }


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with every engineered feature whose inputs are present."""
    out = fix_days_employed(df)
    cols = set(out.columns)
    new: dict[str, pd.Series] = {}

    def has(*names: str) -> bool:
        return all(n in cols for n in names)

    if has("AMT_CREDIT", "AMT_INCOME_TOTAL"):
        new["CREDIT_INCOME_RATIO"] = safe_divide(out["AMT_CREDIT"], out["AMT_INCOME_TOTAL"])
    if has("AMT_ANNUITY", "AMT_INCOME_TOTAL"):
        new["ANNUITY_INCOME_RATIO"] = safe_divide(out["AMT_ANNUITY"], out["AMT_INCOME_TOTAL"])
    if has("AMT_ANNUITY", "AMT_CREDIT"):
        new["CREDIT_TERM"] = safe_divide(out["AMT_ANNUITY"], out["AMT_CREDIT"])
    if has("AMT_GOODS_PRICE", "AMT_CREDIT"):
        new["GOODS_CREDIT_RATIO"] = safe_divide(out["AMT_GOODS_PRICE"], out["AMT_CREDIT"])
    if has("DAYS_BIRTH"):
        new["AGE_YEARS"] = -out["DAYS_BIRTH"].astype("float64") / DAYS_PER_YEAR
    if has("DAYS_EMPLOYED", "DAYS_BIRTH"):
        new["EMPLOYED_TO_AGE"] = safe_divide(out["DAYS_EMPLOYED"], out["DAYS_BIRTH"])
    present_ext = [c for c in EXT_SOURCES if c in cols]
    if present_ext:
        new.update(_ext_source_features(out[present_ext]))

    if not new:
        return out
    return pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)


def raw_inputs_for(feature: str) -> list[str]:
    """Map an engineered feature name back to the raw input columns it depends on."""
    return ENGINEERED_INPUTS.get(feature, [feature])


class FeatureEngineer(TransformerMixin, BaseEstimator):
    """sklearn wrapper around add_engineered_features so training and serving share code."""

    def fit(self, X: pd.DataFrame, y=None) -> FeatureEngineer:
        """Record the input columns and the output columns produced."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("FeatureEngineer expects a pandas DataFrame")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        self.feature_names_out_ = np.asarray(
            add_engineered_features(X.head(1)).columns, dtype=object
        )
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply the engineering step."""
        return add_engineered_features(X)

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Names of the columns produced by transform."""
        return self.feature_names_out_
