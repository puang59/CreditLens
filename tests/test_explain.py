"""Tests for SHAP reason-code mapping."""

import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMClassifier

from creditlens.features.preprocessing import build_full_pipeline, infer_columns
from creditlens.models.explain import aggregate_to_raw, lgbm_contributions, reason_codes

NAMES = [
    "num__EXT_SOURCE_2",
    "num__AMT_CREDIT",
    "num__missingindicator_EXT_SOURCE_1",
    "num__EXT_SOURCE_1",
    "cat__NAME_INCOME_TYPE_Working",
    "cat__NAME_INCOME_TYPE_Pensioner",
    "num__DAYS_BIRTH",
]
CATS = ["NAME_INCOME_TYPE"]


def test_aggregate_folds_onehot_and_indicator():
    agg = aggregate_to_raw(np.array([0.5, 0.1, 0.2, 0.05, 0.3, -0.1, -0.4]), NAMES, CATS)
    assert agg["EXT_SOURCE_1"] == pytest.approx(0.25)
    assert agg["NAME_INCOME_TYPE"] == pytest.approx(0.2)
    assert len(agg) == 5


def test_reason_codes_top_positive_only_and_readable():
    shap_row = np.array([0.5, 0.1, 0.2, 0.05, 0.3, -0.1, -0.4])
    raw = {"NAME_INCOME_TYPE": "Working", "EXT_SOURCE_1": np.nan, "EXT_SOURCE_2": 0.2}
    reasons = reason_codes(shap_row, NAMES, top_k=3, cat_cols=CATS, raw_values=raw)
    assert [r["feature"] for r in reasons] == [
        "EXT_SOURCE_2",
        "EXT_SOURCE_1 is missing",
        "NAME_INCOME_TYPE=Working",
    ]
    assert reasons[0]["impact"] == pytest.approx(0.5)
    assert all(r["impact"] > 0 for r in reasons)
    assert not any("__" in r["feature"] for r in reasons)


def test_reason_codes_fewer_than_k_when_few_positive():
    reasons = reason_codes(np.array([-1.0, 0.2]), ["num__a", "num__b"], top_k=3)
    assert reasons == [{"feature": "b", "impact": 0.2}]


def test_native_contributions_sum_to_log_odds():
    rng = np.random.default_rng(0)
    n = 400
    X = pd.DataFrame(
        {
            "EXT_SOURCE_2": rng.random(n),
            "AMT_CREDIT": rng.uniform(1e4, 1e6, n),
            "AMT_INCOME_TOTAL": rng.uniform(1e4, 1e5, n),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
        }
    )
    y = (rng.random(n) < 1 / (1 + np.exp(4 * X["EXT_SOURCE_2"] - 1))).astype(int)
    num, cat = infer_columns(X)
    pipe = build_full_pipeline(
        LGBMClassifier(n_estimators=20, verbose=-1, random_state=0), num, cat, False
    ).fit(X, y)
    contrib, names = lgbm_contributions(pipe, X)
    assert contrib.shape == (n, len(names))
    raw_margin = pipe[-1].predict_proba(pipe[:-1].transform(X), raw_score=True)
    bias = pipe[-1].booster_.predict(np.asarray(pipe[:-1].transform(X)), pred_contrib=True)[:, -1]
    np.testing.assert_allclose(contrib.sum(axis=1) + bias, raw_margin, rtol=1e-5, atol=1e-6)
