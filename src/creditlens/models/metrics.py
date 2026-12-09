"""Credit-risk evaluation metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
    roc_curve,
)


def ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Kolmogorov-Smirnov statistic: max(TPR - FPR) over the ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    return float(np.max(tpr - fpr))


def compute_metrics(y_true, y_prob) -> dict[str, float]:
    """Return ROC-AUC, PR-AUC, Gini, KS, Brier, log loss and positive rates."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    auc = roc_auc_score(y_true, y_prob)
    return {
        "roc_auc": float(auc),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "gini": float(2 * auc - 1),
        "ks": ks_statistic(y_true, y_prob),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])),
        "positive_rate": float(y_true.mean()),
        "mean_pd": float(y_prob.mean()),
    }


def bootstrap_ci(
    y_true,
    y_prob,
    metric_fns: dict,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, dict[str, float]]:
    """Percentile bootstrap confidence intervals for each metric function."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples: dict[str, list[float]] = {k: [] for k in metric_fns}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_prob[idx]
        if yt.min() == yt.max():  # pragma: no cover - degenerate resample
            continue
        for name, fn in metric_fns.items():
            samples[name].append(float(fn(yt, yp)))
    out = {}
    for name, vals in samples.items():
        arr = np.asarray(vals)
        out[name] = {
            "point": float(metric_fns[name](y_true, y_prob)),
            "lower": float(np.quantile(arr, alpha / 2)),
            "upper": float(np.quantile(arr, 1 - alpha / 2)),
        }
    return out


DEFAULT_CI_METRICS = {
    "roc_auc": roc_auc_score,
    "pr_auc": average_precision_score,
    "ks": ks_statistic,
}
