"""Tests for the preprocessing pipeline."""

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from creditlens.features.preprocessing import (
    build_full_pipeline,
    build_preprocessor,
    infer_columns,
    raw_column_for,
    readable_feature_name,
)


@pytest.fixture
def frames() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(1)
    n = 500
    train = pd.DataFrame(
        {
            "AMT_CREDIT": rng.uniform(1e4, 1e6, n),
            "AMT_INCOME_TOTAL": rng.uniform(1e4, 5e5, n),
            "EXT_SOURCE_2": np.where(rng.random(n) < 0.2, np.nan, rng.random(n)),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner", "State servant"], n),
            "OCCUPATION_TYPE": pd.Series(rng.choice(["Laborers", "Drivers", None], n)),
        }
    )
    val = train.head(50).copy()
    val.loc[0, "NAME_INCOME_TYPE"] = "Businessman"  # unseen category
    val.loc[1, "AMT_CREDIT"] = np.nan
    return train, val


def test_infer_columns_after_engineering(frames):
    train, _ = frames
    num, cat = infer_columns(train)
    assert "CREDIT_INCOME_RATIO" in num
    assert set(cat) == {"NAME_INCOME_TYPE", "OCCUPATION_TYPE"}


@pytest.mark.parametrize("scale", [True, False])
def test_unseen_category_stable_columns_and_no_nan(frames, scale):
    train, val = frames
    num, cat = infer_columns(train)
    pipe = build_full_pipeline(DummyClassifier(), num, cat, scale=scale)
    pre = pipe[:-1]
    xt_train = pre.fit_transform(train)
    xt_val = pre.transform(val)
    assert xt_train.shape[1] == xt_val.shape[1]
    assert np.isfinite(xt_val).all()
    assert len(pre[-1].get_feature_names_out()) == xt_val.shape[1]


def test_preprocessor_without_categoricals():
    df = pd.DataFrame({"a": [1.0, np.nan, 3.0]})
    out = build_preprocessor(["a"], [], scale=False).fit_transform(df)
    assert out.shape == (3, 2)  # value + missing indicator


def test_readable_names():
    cats = ["NAME_INCOME_TYPE", "NAME_INCOME"]
    assert readable_feature_name("num__AMT_CREDIT") == "AMT_CREDIT"
    assert (
        readable_feature_name("cat__NAME_INCOME_TYPE_Working", cats) == "NAME_INCOME_TYPE=Working"
    )
    assert readable_feature_name("num__missingindicator_EXT_SOURCE_1") == "EXT_SOURCE_1 is missing"
    assert raw_column_for("cat__NAME_INCOME_TYPE_Working", cats) == "NAME_INCOME_TYPE"
    assert raw_column_for("num__missingindicator_EXT_SOURCE_1", cats) == "EXT_SOURCE_1"
