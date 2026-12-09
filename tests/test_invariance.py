"""Behavioural (invariance / directional) tests on the serving model."""

from __future__ import annotations

import numpy as np
import pytest

N_ROWS = 50


@pytest.fixture(scope="module")
def sample(holdout):
    return holdout.drop(columns="TARGET").sample(n=N_ROWS, random_state=42).reset_index(drop=True)


def _pd(predictor, df):
    return predictor.pipeline.predict_proba(predictor.to_frame(df.to_dict("records")))[:, 1]


def test_higher_external_score_never_raises_risk_on_average(predictor, sample):
    if "EXT_SOURCE_2" not in sample:
        pytest.skip("EXT_SOURCE_2 is not a serving input")
    base = _pd(predictor, sample)
    bumped = sample.assign(EXT_SOURCE_2=(sample["EXT_SOURCE_2"] + 0.2).clip(upper=1.0))
    new = _pd(predictor, bumped)
    assert new.mean() <= base.mean()
    assert np.mean(new <= base + 1e-12) >= 0.90


def test_doubling_income_never_raises_risk(predictor, sample):
    # guaranteed by the monotone constraints on income and the income ratios
    if "AMT_INCOME_TOTAL" not in sample:
        pytest.skip("AMT_INCOME_TOTAL is not a serving input")
    base = _pd(predictor, sample)
    richer = _pd(predictor, sample.assign(AMT_INCOME_TOTAL=sample["AMT_INCOME_TOTAL"] * 2))
    assert np.all(richer <= base + 1e-12)
    assert richer.mean() < base.mean()


def test_irrelevant_row_order_does_not_change_scores(predictor, sample):
    base = _pd(predictor, sample)
    shuffled = _pd(predictor, sample.iloc[::-1].reset_index(drop=True))[::-1]
    np.testing.assert_allclose(base, shuffled)
