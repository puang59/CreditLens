"""Tests for the fairness helpers."""

import numpy as np
import pandas as pd
import pytest

from creditlens.models.fairness import age_bucket, disparate_impact, fairness_report


def test_age_bucket_edges():
    days = pd.Series([-24.9 * 365.25, -25 * 365.25, -45 * 365.25, -61 * 365.25])
    assert age_bucket(days).tolist() == ["<25", "25-40", "40-60", "60+"]


def test_disparate_impact():
    assert disparate_impact(pd.Series([0.4, 0.8])) == pytest.approx(0.5)


def test_fairness_report_shapes():
    rng = np.random.default_rng(0)
    n = 1000
    X = pd.DataFrame(
        {
            "CODE_GENDER": rng.choice(["F", "M"], n),
            "DAYS_BIRTH": -rng.integers(20 * 365, 70 * 365, n),
        }
    )
    y = rng.integers(0, 2, n)
    p = np.clip(y * 0.2 + rng.random(n) * 0.5, 0, 1)
    table, di = fairness_report(y, p, 0.3, (0.25, 0.35), X)
    assert set(table["attribute"]) == {"CODE_GENDER", "age_bucket"}
    assert {"approval_rate", "tpr", "fpr", "auc", "n"} <= set(table.columns)
    assert 0 < di["CODE_GENDER"] <= 1
