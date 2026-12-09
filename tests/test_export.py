"""Tests for serving-column selection and the exported input schema."""

import numpy as np
import pandas as pd


def test_select_serving_columns_expands_engineered_and_skips_sql():
    from creditlens.models.export import select_serving_columns

    imp = pd.Series(
        {
            "EXT_SOURCE_MEAN": 5.0,
            "bureau_debt_ratio": 4.0,
            "CREDIT_TERM": 3.0,
            "CODE_GENDER": 2.0,
            "AMT_CREDIT": 1.0,
        }
    )
    avail = [
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
        "AMT_ANNUITY",
        "AMT_CREDIT",
        "CODE_GENDER",
    ]
    cols = select_serving_columns(imp, 5, avail, exclude=["CODE_GENDER"])
    assert cols == ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_ANNUITY", "AMT_CREDIT"]


def test_input_schema_types():
    from creditlens.models.export import input_schema

    X = pd.DataFrame({"a": [1.0, 2.5, np.nan], "b": ["x", "y", "x"], "c": [1, 2, 3]})
    schema = {s["name"]: s for s in input_schema(X, ["b"])}
    assert schema["a"]["type"] == "number" and schema["a"]["nullable"]
    assert schema["b"]["categories"] == ["x", "y"]
    assert schema["c"]["type"] == "integer"


def test_example_request_uses_medians_and_top_category(tiny_df):
    import pytest

    from creditlens.models.export import example_request, input_schema

    schema = input_schema(tiny_df, ["NAME_INCOME_TYPE"])
    ex = example_request(schema)
    assert set(ex) == set(tiny_df.columns)
    assert ex["NAME_INCOME_TYPE"] == tiny_df["NAME_INCOME_TYPE"].value_counts().index[0]
    assert isinstance(ex["DAYS_BIRTH"], int) and ex["DAYS_BIRTH"] < 0
    assert ex["AMT_CREDIT"] == pytest.approx(tiny_df["AMT_CREDIT"].median(), rel=1e-4)


def test_example_request_leaves_mostly_missing_fields_null(tiny_df):
    from creditlens.models.export import example_request, input_schema

    df = tiny_df.assign(OWN_CAR_AGE=[5.0] * 10 + [None] * 40)
    assert example_request(input_schema(df, ["NAME_INCOME_TYPE"]))["OWN_CAR_AGE"] is None
