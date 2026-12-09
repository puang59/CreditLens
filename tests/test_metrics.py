"""Tests for evaluation metrics on toy arrays with known answers."""

import numpy as np
import pytest

from creditlens.models.metrics import (
    DEFAULT_CI_METRICS,
    bootstrap_ci,
    compute_metrics,
    ks_statistic,
)


def test_perfect_separation():
    y = np.array([0, 0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.3, 0.8, 0.9])
    m = compute_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(1.0)
    assert m["gini"] == pytest.approx(1.0)
    assert m["ks"] == pytest.approx(1.0)
    assert m["pr_auc"] == pytest.approx(1.0)
    assert m["positive_rate"] == pytest.approx(0.4)


def test_known_auc_ks_and_pr_auc():
    # positives at 0.4 and 0.8, negatives at 0.2, 0.6 -> 3 of 4 pairs ordered: AUC 0.75
    y = np.array([0, 1, 0, 1])
    p = np.array([0.2, 0.4, 0.6, 0.8])
    m = compute_metrics(y, p)
    assert m["roc_auc"] == pytest.approx(0.75)
    assert m["gini"] == pytest.approx(0.5)
    # threshold 0.4: TPR=1, FPR=0.5 -> 0.5 ; threshold 0.8: TPR=0.5, FPR=0 -> 0.5
    assert ks_statistic(y, p) == pytest.approx(0.5)
    # ranked: 0.8(+) P=1 R=.5 ; 0.6(-) ; 0.4(+) P=2/3 R=1 -> AP = .5*1 + .5*(2/3)
    assert m["pr_auc"] == pytest.approx(0.5 + 0.5 * 2 / 3)


def test_brier_and_logloss_on_constant_prediction():
    y = np.array([0, 1])
    m = compute_metrics(y, np.array([0.5, 0.5]))
    assert m["brier"] == pytest.approx(0.25)
    assert m["log_loss"] == pytest.approx(np.log(2))


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.clip(y * 0.3 + rng.random(400) * 0.7, 0, 1)
    ci = bootstrap_ci(y, p, DEFAULT_CI_METRICS, n_boot=200, seed=42)
    for name, c in ci.items():
        assert c["lower"] <= c["point"] <= c["upper"], name
