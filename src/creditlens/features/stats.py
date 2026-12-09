"""Statistical association tests between features and a binary target."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def cramers_v(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Chi-square test of independence; returns (p_value, Cramer's V)."""
    table = pd.crosstab(x.astype(object).fillna("MISSING"), y)
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    n = table.to_numpy().sum()
    k = min(table.shape) - 1
    v = np.sqrt(chi2 / (n * k)) if k > 0 else 0.0
    return float(p), float(v)


def rank_biserial(x: pd.Series, y: pd.Series) -> tuple[float, float]:
    """Mann-Whitney U test of x between y==1 and y==0; returns (p_value, rank-biserial r).

    r = 2*U1/(n1*n0) - 1, positive when defaulters (y==1) tend to have larger x.
    """
    x = pd.to_numeric(x, errors="coerce")
    mask = x.notna()
    x, y = x[mask].to_numpy(float), np.asarray(y)[mask.to_numpy()]
    a, b = x[y == 1], x[y == 0]
    if len(a) == 0 or len(b) == 0:
        return float("nan"), float("nan")
    u1, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return float(p), float(2 * u1 / (len(a) * len(b)) - 1)


def association_table(df: pd.DataFrame, target: pd.Series, cat_cols, num_cols) -> pd.DataFrame:
    """One row per feature: test used, p-value and effect size, sorted by |effect|."""
    rows = []
    for col in cat_cols:
        p, v = cramers_v(df[col], target)
        rows.append(
            {"feature": col, "test": "chi2", "p_value": p, "effect": "cramers_v", "effect_size": v}
        )
    for col in num_cols:
        p, r = rank_biserial(df[col], target)
        rows.append(
            {
                "feature": col,
                "test": "mann_whitney",
                "p_value": p,
                "effect": "rank_biserial",
                "effect_size": r,
            }
        )
    out = pd.DataFrame(rows)
    out["abs_effect"] = out["effect_size"].abs()
    return (
        out.sort_values("abs_effect", ascending=False)
        .drop(columns="abs_effect")
        .reset_index(drop=True)
    )
