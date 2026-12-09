"""Cost-based decision threshold and the APPROVE / REVIEW / REJECT policy."""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np

logger = logging.getLogger(__name__)

Decision = Literal["APPROVE", "REVIEW", "REJECT"]
DEFAULT_GRID = np.round(np.linspace(0.01, 0.99, 99), 4)


def confusion_at(y_true, y_prob, t: float) -> dict[str, int]:
    """Confusion counts when PD >= t is treated as a predicted default (reject)."""
    y_true = np.asarray(y_true).astype(int)
    pred = np.asarray(y_prob) >= t
    return {
        "tp": int(np.sum(pred & (y_true == 1))),
        "fp": int(np.sum(pred & (y_true == 0))),
        "tn": int(np.sum(~pred & (y_true == 0))),
        "fn": int(np.sum(~pred & (y_true == 1))),
    }


def expected_cost(y_true, y_prob, t: float, c_fn: float, c_fp: float) -> float:
    """Average misclassification cost per applicant at threshold t."""
    cm = confusion_at(y_true, y_prob, t)
    n = sum(cm.values())
    return (c_fn * cm["fn"] + c_fp * cm["fp"]) / n


def optimal_threshold(
    y_true, y_prob, c_fn: float, c_fp: float, grid: np.ndarray = DEFAULT_GRID
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return (t*, grid, costs) where t* minimises expected cost over the grid."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=float)
    costs = np.array([expected_cost(y_true, y_prob, t, c_fn, c_fp) for t in grid])
    return float(grid[int(np.argmin(costs))]), np.asarray(grid), costs


def bayes_threshold(c_fn: float, c_fp: float) -> float:
    """Theoretical optimum for perfectly calibrated PDs: c_fp / (c_fp + c_fn)."""
    return c_fp / (c_fp + c_fn)


def review_band(t_star: float, width: float) -> tuple[float, float]:
    """REVIEW zone [t* - w/2, t* + w/2] clipped to [0, 1]."""
    return round(max(0.0, t_star - width / 2), 4), round(min(1.0, t_star + width / 2), 4)


def decide(pd_: float, t: float, band: tuple[float, float]) -> Decision:
    """Map a PD to APPROVE (< band_low), REVIEW (within band) or REJECT (> band_high)."""
    low, high = band
    if pd_ < low:
        return "APPROVE"
    if pd_ <= high:
        return "REVIEW"
    return "REJECT"


def decide_many(pds, band: tuple[float, float]) -> np.ndarray:
    """Vectorised decide() over an array of PDs."""
    pds = np.asarray(pds, dtype=float)
    low, high = band
    return np.where(pds < low, "APPROVE", np.where(pds <= high, "REVIEW", "REJECT"))


def threshold_report(y_true, y_prob, t: float, c_fn: float, c_fp: float) -> dict[str, float]:
    """Precision, recall, FPR, approval rate and expected cost at threshold t."""
    cm = confusion_at(y_true, y_prob, t)
    n = sum(cm.values())
    precision = cm["tp"] / (cm["tp"] + cm["fp"]) if cm["tp"] + cm["fp"] else 0.0
    recall = cm["tp"] / (cm["tp"] + cm["fn"]) if cm["tp"] + cm["fn"] else 0.0
    fpr = cm["fp"] / (cm["fp"] + cm["tn"]) if cm["fp"] + cm["tn"] else 0.0
    return {
        "threshold": float(t),
        "precision": precision,
        "recall": recall,
        "fpr": fpr,
        "approval_rate": (cm["tn"] + cm["fn"]) / n,
        "expected_cost": (c_fn * cm["fn"] + c_fp * cm["fp"]) / n,
        **cm,
    }


def f1_optimal_threshold(y_true, y_prob, grid: np.ndarray = DEFAULT_GRID) -> float:
    """Threshold on the grid that maximises F1."""
    best_t, best_f1 = 0.5, -1.0
    for t in grid:
        r = threshold_report(y_true, y_prob, t, 1.0, 1.0)
        denom = r["precision"] + r["recall"]
        f1 = 2 * r["precision"] * r["recall"] / denom if denom else 0.0
        if f1 > best_f1:
            best_t, best_f1 = float(t), f1
    return best_t


def select_threshold(y_true, y_prob, c_fn: float, c_fp: float, band_width: float, ratios) -> dict:
    """Cost-optimal t*, its review band, a comparison table and the cost-ratio sensitivity."""
    t_star, grid, costs = optimal_threshold(y_true, y_prob, c_fn, c_fp)
    band = review_band(t_star, band_width)
    t_f1 = f1_optimal_threshold(y_true, y_prob)
    comparison = {
        name: threshold_report(y_true, y_prob, t, c_fn, c_fp)
        for name, t in (("t=0.5", 0.5), ("F1-optimal", t_f1), ("cost-optimal t*", t_star))
    }
    sensitivity = []
    for ratio in ratios:
        t_r, _, costs_r = optimal_threshold(y_true, y_prob, float(ratio), 1.0)
        rep = threshold_report(y_true, y_prob, t_r, float(ratio), 1.0)
        sensitivity.append(
            {
                "fn_fp_ratio": f"{ratio}:1",
                "t_star": t_r,
                "bayes_t": bayes_threshold(float(ratio), 1.0),
                "approval_rate": rep["approval_rate"],
                "recall": rep["recall"],
                "expected_cost": float(costs_r.min()),
            }
        )
    base_cost = comparison["t=0.5"]["expected_cost"]
    return {
        "t_star": t_star,
        "band_low": band[0],
        "band_high": band[1],
        "c_fn": c_fn,
        "c_fp": c_fp,
        "bayes_t": bayes_threshold(c_fn, c_fp),
        "cost_reduction_vs_0_5_pct": (
            100 * (base_cost - float(costs.min())) / base_cost if base_cost else 0.0
        ),
        "comparison": comparison,
        "sensitivity": sensitivity,
        "_grid": grid,
        "_costs": costs,
    }


def main() -> dict:  # pragma: no cover - orchestration
    """Choose t* on calibrated VAL-B PDs; save threshold.json, tables and the cost curve."""
    import json

    import joblib
    import pandas as pd

    from creditlens.config import get_config
    from creditlens.models import plots
    from creditlens.models.calibrate import load_val_halves, selected_method

    cfg = get_config()
    biz = cfg.business
    cal_pipe = joblib.load(cfg.paths.artifacts / "calibrated_full_pipeline.joblib")
    X_b, y_b = load_val_halves(cfg)["B"]
    p_b = cal_pipe.predict_proba(X_b)[:, 1]
    res = select_threshold(
        y_b,
        p_b,
        biz.cost_false_negative,
        biz.cost_false_positive,
        biz.review_band_width,
        biz.cost_ratios_for_sensitivity,
    )
    plots.cost_curve_figure(
        res["_grid"],
        res["_costs"],
        res["t_star"],
        (res["band_low"], res["band_high"]),
        cfg.paths.figures / "cost_vs_threshold.png",
    )
    pd.DataFrame(res["comparison"]).T.to_csv(cfg.paths.metrics / "threshold_comparison.csv")
    pd.DataFrame(res["sensitivity"]).to_csv(
        cfg.paths.metrics / "threshold_sensitivity.csv", index=False
    )
    keys = ("t_star", "band_low", "band_high", "c_fn", "c_fp")
    thr = {k: res[k] for k in keys} | {
        "chosen_on": f"served PDs (calibration: {selected_method(cfg)}), VAL half B"
    }
    (cfg.paths.artifacts / "threshold.json").write_text(json.dumps(thr, indent=2) + "\n")
    clean = {k: v for k, v in res.items() if not k.startswith("_")}
    (cfg.paths.metrics / "threshold.json").write_text(json.dumps(clean, indent=2) + "\n")
    return clean


if __name__ == "__main__":  # pragma: no cover
    from creditlens.config import setup_logging

    setup_logging()
    out = main()
    logger.info(
        "t*=%.2f band=[%.2f, %.2f], expected cost %.1f%% lower than t=0.5",
        out["t_star"],
        out["band_low"],
        out["band_high"],
        out["cost_reduction_vs_0_5_pct"],
    )
