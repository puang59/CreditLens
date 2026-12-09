"""Matplotlib figure helpers used across the modelling phases."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402


def _save(fig, path: Path) -> Path:  # pragma: no cover - plotting
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def roc_pr_figure(y_true, y_prob, title: str, path: Path) -> Path:  # pragma: no cover - plotting
    """Side-by-side ROC and precision-recall curves."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(fpr, tpr)
    a1.plot([0, 1], [0, 1], "--", color="grey")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title=f"ROC - {title}")
    a2.plot(rec, prec)
    a2.axhline(np.mean(y_true), ls="--", color="grey", label="base rate")
    a2.set(xlabel="Recall", ylabel="Precision", title=f"Precision-Recall - {title}")
    a2.legend()
    return _save(fig, path)


def importance_figure(
    names: list[str], values: np.ndarray, title: str, path: Path, top: int = 30
) -> Path:  # pragma: no cover - plotting
    """Horizontal bar chart of the top-N feature importances."""
    order = np.argsort(values)[::-1][:top][::-1]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.28 * len(order))))
    ax.barh([names[i] for i in order], values[order])
    ax.set(title=title, xlabel="importance")
    return _save(fig, path)


def reliability_figure(
    curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path, title: str
) -> Path:  # pragma: no cover - plotting
    """Reliability diagram: one line per (y_true, y_prob) pair."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot([0, 1], [0, 1], "--", color="grey", label="perfectly calibrated")
    for label, (y, p) in curves.items():
        frac_pos, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac_pos, "o-", label=label)
    ax.set(xlabel="Mean predicted PD", ylabel="Observed default rate", title=title)
    ax.legend()
    return _save(fig, path)


def cost_curve_figure(
    grid: np.ndarray, costs: np.ndarray, t_star: float, band: tuple[float, float], path: Path
) -> Path:  # pragma: no cover - plotting
    """Expected cost per applicant against the decision threshold."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(grid, costs)
    ax.axvline(t_star, color="red", label=f"t* = {t_star:.2f}")
    ax.axvspan(*band, color="orange", alpha=0.2, label="review band")
    ax.axvline(0.5, color="grey", ls="--", label="t = 0.5")
    ax.set(
        xlabel="Threshold on PD", ylabel="Expected cost per applicant", title="Cost vs threshold"
    )
    ax.legend()
    return _save(fig, path)
