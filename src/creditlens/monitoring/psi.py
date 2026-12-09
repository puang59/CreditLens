"""Population Stability Index for numeric and categorical features."""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-6


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """PSI between two numeric samples using quantile bins of the expected sample."""
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    expected, actual = expected[~np.isnan(expected)], actual[~np.isnan(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return float("nan")
    qs = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if len(qs) < 2:  # constant reference: compare "equal to constant" vs not
        qs = np.array([qs[0] - 1, qs[0] + 1])
    qs[0], qs[-1] = -np.inf, np.inf
    e = np.histogram(expected, qs)[0] / len(expected)
    a = np.histogram(actual, qs)[0] / len(actual)
    e, a = np.clip(e, EPS, None), np.clip(a, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def categorical_psi(expected: pd.Series, actual: pd.Series) -> float:
    """PSI over category frequencies (missing treated as its own category)."""
    e = pd.Series(expected).astype(object).fillna("__MISSING__")
    a = pd.Series(actual).astype(object).fillna("__MISSING__")
    cats = sorted(set(e) | set(a), key=str)
    e_freq = e.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    a_freq = a.value_counts(normalize=True).reindex(cats, fill_value=0).to_numpy()
    e_freq, a_freq = np.clip(e_freq, EPS, None), np.clip(a_freq, EPS, None)
    return float(np.sum((a_freq - e_freq) * np.log(a_freq / e_freq)))


def psi_status(v: float) -> str:
    """Traffic-light label: <0.1 stable, 0.1-0.25 monitor, >0.25 retrain."""
    if np.isnan(v):
        return "n/a"
    if v < 0.1:
        return "stable"
    if v <= 0.25:
        return "monitor"
    return "retrain"


def psi_table(reference: pd.DataFrame, current: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    """PSI for every shared column, numeric or categorical, sorted descending."""
    rows = []
    for col in reference.columns:
        if col not in current.columns:
            continue
        ref, cur = reference[col], current[col]
        if pd.api.types.is_numeric_dtype(ref) and not pd.api.types.is_bool_dtype(ref):
            value, kind = psi(ref.to_numpy(float), pd.to_numeric(cur).to_numpy(float), bins), "num"
        else:
            value, kind = categorical_psi(ref, cur), "cat"
        rows.append({"feature": col, "type": kind, "psi": value, "status": psi_status(value)})
    return pd.DataFrame(rows).sort_values("psi", ascending=False).reset_index(drop=True)
