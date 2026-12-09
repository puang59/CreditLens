"""Tests for domain feature engineering."""

import numpy as np
import pandas as pd
import pytest

from creditlens.features.engineering import (
    DAYS_EMPLOYED_ANOMALY,
    FeatureEngineer,
    add_engineered_features,
    raw_inputs_for,
    safe_divide,
)


@pytest.fixture
def rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": [100_000.0, 50_000.0, 0.0],
            "AMT_CREDIT": [500_000.0, 200_000.0, 300_000.0],
            "AMT_ANNUITY": [25_000.0, 10_000.0, 15_000.0],
            "AMT_GOODS_PRICE": [450_000.0, 200_000.0, np.nan],
            "DAYS_BIRTH": [-36525, -18262, -10000],
            "DAYS_EMPLOYED": [-3652, DAYS_EMPLOYED_ANOMALY, -1000],
            "EXT_SOURCE_1": [0.5, np.nan, np.nan],
            "EXT_SOURCE_2": [0.4, 0.6, np.nan],
            "EXT_SOURCE_3": [0.3, 0.2, np.nan],
        }
    )


def test_ratios_hand_computed(rows):
    out = add_engineered_features(rows)
    assert out.loc[0, "CREDIT_INCOME_RATIO"] == pytest.approx(5.0)
    assert out.loc[0, "ANNUITY_INCOME_RATIO"] == pytest.approx(0.25)
    assert out.loc[0, "CREDIT_TERM"] == pytest.approx(0.05)
    assert out.loc[0, "GOODS_CREDIT_RATIO"] == pytest.approx(0.9)
    assert out.loc[0, "AGE_YEARS"] == pytest.approx(100.0)
    assert out.loc[0, "EMPLOYED_TO_AGE"] == pytest.approx(3652 / 36525)


def test_days_employed_anomaly_becomes_nan_with_flag(rows):
    out = add_engineered_features(rows)
    assert np.isnan(out.loc[1, "DAYS_EMPLOYED"])
    assert out["DAYS_EMPLOYED_ANOM"].tolist() == [0, 1, 0]
    assert np.isnan(out.loc[1, "EMPLOYED_TO_AGE"])


def test_zero_denominator_gives_nan_not_inf(rows):
    out = add_engineered_features(rows)
    assert np.isnan(out.loc[2, "CREDIT_INCOME_RATIO"])
    assert np.isnan(out.loc[2, "ANNUITY_INCOME_RATIO"])
    numeric = out.select_dtypes("number").to_numpy(dtype=float)
    assert not np.isinf(numeric).any()


def test_ext_source_nan_aware(rows):
    out = add_engineered_features(rows)
    assert out.loc[0, "EXT_SOURCE_MEAN"] == pytest.approx(0.4)
    assert out.loc[0, "EXT_SOURCE_MIN"] == pytest.approx(0.3)
    assert out.loc[0, "EXT_SOURCE_PROD"] == pytest.approx(0.06)
    assert out.loc[0, "EXT_SOURCE_STD"] == pytest.approx(np.std([0.5, 0.4, 0.3]))
    assert out.loc[1, "EXT_SOURCE_MEAN"] == pytest.approx(0.4)
    assert out.loc[1, "EXT_SOURCE_PROD"] == pytest.approx(0.12)
    for col in ("EXT_SOURCE_MEAN", "EXT_SOURCE_STD", "EXT_SOURCE_MIN", "EXT_SOURCE_PROD"):
        assert np.isnan(out.loc[2, col]), col


def test_does_not_mutate_input(rows):
    before = rows.copy()
    add_engineered_features(rows)
    pd.testing.assert_frame_equal(rows, before)


def test_partial_columns_only_builds_what_it_can():
    df = pd.DataFrame({"AMT_CREDIT": [100.0], "AMT_INCOME_TOTAL": [50.0]})
    out = add_engineered_features(df)
    assert "CREDIT_INCOME_RATIO" in out
    assert "CREDIT_TERM" not in out
    assert "DAYS_EMPLOYED_ANOM" not in out


def test_safe_divide_handles_zero_and_nan():
    res = safe_divide(pd.Series([1.0, 1.0, np.nan]), pd.Series([0.0, np.nan, 2.0]))
    assert res.isna().all()


def test_transformer_matches_function_and_names(rows):
    fe = FeatureEngineer().fit(rows)
    out = fe.transform(rows)
    pd.testing.assert_frame_equal(out, add_engineered_features(rows))
    assert list(fe.get_feature_names_out()) == list(out.columns)


def test_transformer_rejects_arrays():
    with pytest.raises(TypeError):
        FeatureEngineer().fit(np.zeros((2, 2)))


def test_raw_inputs_mapping():
    assert raw_inputs_for("CREDIT_TERM") == ["AMT_ANNUITY", "AMT_CREDIT"]
    assert raw_inputs_for("AMT_CREDIT") == ["AMT_CREDIT"]
