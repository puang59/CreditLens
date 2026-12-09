"""Tests for the statistical association helpers."""

import numpy as np
import pandas as pd
import pytest

from creditlens.features.stats import association_table, cramers_v, rank_biserial


def test_cramers_v_perfect_and_null_association():
    y = pd.Series([0, 1] * 100)
    p, v = cramers_v(y.map({0: "a", 1: "b"}), y)
    assert v == pytest.approx(1.0)
    assert p < 1e-10
    _, v0 = cramers_v(pd.Series(["a", "a", "b", "b"] * 50), pd.Series([0, 1, 0, 1] * 50))
    assert v0 == pytest.approx(0.0, abs=1e-12)


def test_rank_biserial_sign_and_extremes():
    y = pd.Series([0] * 50 + [1] * 50)
    x = pd.Series(np.arange(100, dtype=float))  # defaulters strictly larger
    p, r = rank_biserial(x, y)
    assert r == pytest.approx(1.0)
    assert p < 1e-10
    _, r_neg = rank_biserial(-x, y)
    assert r_neg == pytest.approx(-1.0)


def test_rank_biserial_ignores_nans_and_handles_empty_group():
    y = pd.Series([0, 0, 1, 1])
    _, r = rank_biserial(pd.Series([1.0, np.nan, 3.0, 4.0]), y)
    assert r == pytest.approx(1.0)
    p, r = rank_biserial(pd.Series([1.0, 2.0]), pd.Series([0, 0]))
    assert np.isnan(p) and np.isnan(r)


def test_association_table_sorted_by_effect():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.integers(0, 2, 500))
    df = pd.DataFrame(
        {
            "strong": y * 2.0 + rng.normal(0, 0.1, 500),
            "noise": rng.normal(size=500),
            "cat": rng.choice(["a", "b"], 500),
        }
    )
    table = association_table(df, y, ["cat"], ["strong", "noise"])
    assert table.iloc[0]["feature"] == "strong"
    assert set(table["test"]) == {"chi2", "mann_whitney"}
