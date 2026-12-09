"""Tests for ingestion, validation and splitting on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from creditlens.data.ingest import downcast, memory_mb
from creditlens.data.split import check_split, make_split
from creditlens.data.validate import (
    DataValidationError,
    check_application,
    check_required_columns,
    table_summary,
)


@pytest.fixture
def app_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + n),
            "TARGET": (rng.random(n) < 0.08).astype(int),
            "AMT_INCOME_TOTAL": rng.uniform(1e4, 1e6, n),
            "AMT_CREDIT": rng.uniform(1e4, 2e6, n),
            "DAYS_BIRTH": -rng.integers(7000, 25000, n),
        }
    )


def test_downcast_shrinks_memory_and_keeps_values(app_df):
    out = downcast(app_df)
    assert out["AMT_INCOME_TOTAL"].dtype == np.float32
    assert out["SK_ID_CURR"].dtype == np.int32
    assert out["TARGET"].dtype == np.int8
    assert memory_mb(out) < memory_mb(app_df)
    np.testing.assert_array_equal(out["SK_ID_CURR"], app_df["SK_ID_CURR"])


def test_check_application_passes_on_clean_data(app_df):
    check_application(app_df, "SK_ID_CURR", "TARGET")


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.assign(TARGET=d["TARGET"].replace({0: 2})), "outside"),
        (lambda d: d.assign(AMT_INCOME_TOTAL=-1.0), "AMT_INCOME_TOTAL"),
        (lambda d: d.assign(DAYS_BIRTH=5), "DAYS_BIRTH"),
        (lambda d: d.assign(SK_ID_CURR=1), "unique"),
    ],
)
def test_check_application_raises(app_df, mutate, msg):
    with pytest.raises(DataValidationError, match=msg):
        check_application(mutate(app_df), "SK_ID_CURR", "TARGET")


def test_required_columns_missing_raises(app_df):
    with pytest.raises(DataValidationError, match="EXT_SOURCE_1"):
        check_required_columns(app_df, "application_train")


def test_table_summary_counts_nulls(app_df):
    df = app_df.copy()
    df.loc[:9, "AMT_CREDIT"] = np.nan
    summary = table_summary(df)
    assert summary["rows"] == len(df)
    assert summary["cols_with_nulls"] == 1


def test_split_is_disjoint_complete_and_stratified(app_df):
    split = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    rates = check_split(split, app_df, "SK_ID_CURR", "TARGET")
    counts = split["split"].value_counts(normalize=True)
    assert counts["train"] == pytest.approx(0.70, abs=0.01)
    assert counts["val"] == pytest.approx(0.15, abs=0.01)
    assert set(rates) == {"train", "val", "test"}


def test_split_is_reproducible(app_df):
    a = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    b = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    pd.testing.assert_frame_equal(a, b)


def test_exclude_rows_drops_configured_values():
    from creditlens.data.split import exclude_rows

    df = pd.DataFrame({"CODE_GENDER": ["M", "F", "XNA", "F"], "x": range(4)})
    out = exclude_rows(df, {"CODE_GENDER": ["XNA"]})
    assert out["CODE_GENDER"].tolist() == ["M", "F", "F"]
