"""Tests for the one-shot TEST evaluation bundle."""

from __future__ import annotations

import numpy as np
import pytest

from creditlens.models.final_eval import evaluate, pct_reduction


def test_final_evaluate_bundle():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int)
    p = np.clip(0.05 + 0.5 * (y - 0.1) + rng.random(len(y)) * 0.3, 0, 1)
    thr = {"t_star": 0.2, "band_low": 0.15, "band_high": 0.25, "c_fn": 5.0, "c_fp": 1.0}
    res = evaluate(y, p, p, thr, n_boot=50, seed=42)
    assert set(res["decision_mix"]) == {"APPROVE", "REVIEW", "REJECT"}
    assert sum(res["decision_mix"].values()) == pytest.approx(1.0)
    assert res["ci_95"]["roc_auc"]["lower"] <= res["metrics_calibrated"]["roc_auc"]
    assert sum(res["confusion_at_t_star"].values()) == len(y)


def test_pct_reduction_handles_zero_baseline():
    assert pct_reduction(10.0, 5.0) == pytest.approx(50.0)
    assert pct_reduction(0.0, 0.0) == 0.0
