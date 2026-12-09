"""Tests for cost-based thresholding and the decision policy."""

import numpy as np
import pytest

from creditlens.models.threshold import (
    bayes_threshold,
    decide,
    decide_many,
    expected_cost,
    optimal_threshold,
    review_band,
    threshold_report,
)

LEVELS = np.round(np.arange(0.025, 1.0, 0.05), 3)


def calibrated_toy(levels=LEVELS, per_level=1000):
    """Perfectly calibrated data: at each PD level exactly PD*n rows default."""
    ys, ps = [], []
    for p in levels:
        n_pos = int(round(p * per_level))
        ys += [1] * n_pos + [0] * (per_level - n_pos)
        ps += [p] * per_level
    return np.array(ys), np.array(ps)


@pytest.mark.parametrize("c_fn, c_fp", [(5.0, 1.0), (2.0, 1.0), (10.0, 1.0)])
def test_optimal_threshold_matches_bayes_rule(c_fn, c_fp):
    y, p = calibrated_toy()
    t_star, grid, costs = optimal_threshold(y, p, c_fn, c_fp)
    t_bayes = bayes_threshold(c_fn, c_fp)
    # PD levels are 0.05 apart, so the minimiser lies within one level of the Bayes rule
    assert abs(t_star - t_bayes) <= 0.05
    assert len(grid) == len(costs) == 99
    assert costs.min() == pytest.approx(expected_cost(y, p, t_star, c_fn, c_fp))


def test_expected_cost_hand_computed():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    # t=0.5: FN = 1 (row 3), FP = 1 (row 2) -> (5*1 + 1*1)/4
    assert expected_cost(y, p, 0.5, 5, 1) == pytest.approx(1.5)


def test_decide_band_edges():
    band = (0.10, 0.20)
    assert decide(0.0999, 0.15, band) == "APPROVE"
    assert decide(0.10, 0.15, band) == "REVIEW"
    assert decide(0.20, 0.15, band) == "REVIEW"
    assert decide(0.2001, 0.15, band) == "REJECT"
    np.testing.assert_array_equal(
        decide_many([0.05, 0.10, 0.20, 0.5], band), ["APPROVE", "REVIEW", "REVIEW", "REJECT"]
    )


def test_review_band_is_clipped():
    assert review_band(0.03, 0.10) == (0.0, pytest.approx(0.08))
    assert review_band(0.98, 0.10) == (pytest.approx(0.93), 1.0)


def test_threshold_report_fields():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.1, 0.2])
    r = threshold_report(y, p, 0.5, 5, 1)
    assert r["precision"] == pytest.approx(0.5)
    assert r["recall"] == pytest.approx(0.5)
    assert r["approval_rate"] == pytest.approx(0.5)
    assert r["expected_cost"] == pytest.approx(1.5)


def test_select_threshold_bundle():
    from creditlens.models.threshold import select_threshold

    y, p = calibrated_toy()
    res = select_threshold(y, p, 5.0, 1.0, 0.10, [2, 5, 10])
    assert res["band_low"] < res["t_star"] < res["band_high"]
    assert set(res["comparison"]) == {"t=0.5", "F1-optimal", "cost-optimal t*"}
    assert res["cost_reduction_vs_0_5_pct"] > 0
    ts = [row["t_star"] for row in res["sensitivity"]]
    assert ts == sorted(ts, reverse=True)  # costlier false negatives -> lower threshold
