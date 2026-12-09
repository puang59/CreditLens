"""SHAP explanations: global importance, local waterfalls and human-readable reason codes.

SHAP values explain the *uncalibrated* LightGBM log-odds. Any calibration (isotonic or sigmoid)
is a monotonic map applied afterwards, so the ranking and direction of the reasons are preserved.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from creditlens.features.preprocessing import raw_column_for
from creditlens.models.common import underlying_model

logger = logging.getLogger(__name__)


def aggregate_to_raw(
    shap_row: np.ndarray, feature_names: list[str], cat_cols: list[str]
) -> pd.Series:
    """Sum SHAP over transformed columns that come from the same raw/engineered column."""
    raw = [raw_column_for(n, cat_cols) for n in feature_names]
    return (
        pd.Series(np.asarray(shap_row, dtype=float), index=raw).groupby(level=0, sort=False).sum()
    )


def _format_value(value) -> str:
    """Compact display of a raw input value."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "missing"
    if isinstance(value, float | np.floating):
        return f"{value:.4g}"
    return str(value)


def reason_codes(
    shap_row: np.ndarray,
    feature_names: list[str],
    top_k: int = 3,
    cat_cols: list[str] | None = None,
    raw_values: dict | None = None,
) -> list[dict]:
    """Top-k features pushing toward default (largest positive SHAP), with readable labels.

    One-hot and missing-indicator columns are folded back into their source column; categorical
    reasons are labelled with the applicant's actual value, e.g. ``NAME_INCOME_TYPE=Working``.
    """
    cat_cols = cat_cols or []
    agg = aggregate_to_raw(shap_row, feature_names, cat_cols)
    positive = agg[agg > 0].sort_values(ascending=False).head(top_k)
    reasons = []
    for col, impact in positive.items():
        label = col
        if raw_values is not None and col in raw_values:
            if col in cat_cols:
                label = f"{col}={_format_value(raw_values[col])}"
            elif raw_values[col] is None or (
                isinstance(raw_values[col], float) and np.isnan(raw_values[col])
            ):
                label = f"{col} is missing"
        reasons.append({"feature": label, "impact": round(float(impact), 4)})
    return reasons


def lgbm_contributions(pipe: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """TreeSHAP values (log-odds) via LightGBM's native pred_contrib; drops the bias column."""
    Xt = pipe[:-1].transform(X)
    booster = underlying_model(pipe).booster_
    contrib = booster.predict(np.asarray(Xt), pred_contrib=True)
    names = list(pipe.named_steps["preprocess"].get_feature_names_out())
    return np.asarray(contrib)[:, :-1], names


def main() -> None:  # pragma: no cover - orchestration and plotting
    """Global SHAP plots + waterfalls for low/mid/high PD applicants on VAL half B."""
    import joblib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import shap

    from creditlens.config import get_config
    from creditlens.features.preprocessing import readable_feature_name
    from creditlens.models.calibrate import load_val_halves
    from creditlens.models.common import write_json

    cfg = get_config()
    figs = cfg.paths.figures
    cal_pipe = joblib.load(cfg.paths.artifacts / "calibrated_full_pipeline.joblib")
    X_b, _ = load_val_halves(cfg)["B"]
    sample = X_b.sample(n=min(5000, len(X_b)), random_state=cfg.random_state).reset_index(drop=True)
    pre = cal_pipe[:-1]
    cat_cols = list(pre.named_steps["preprocess"].transformers_[1][2])
    names = list(pre.named_steps["preprocess"].get_feature_names_out())
    readable = [readable_feature_name(n, cat_cols) for n in names]
    Xt = pd.DataFrame(pre.transform(sample), columns=readable)

    model = underlying_model(cal_pipe)
    explainer = shap.TreeExplainer(model.booster_)
    sv = explainer(Xt)
    if sv.values.ndim == 3:  # some versions return one slice per class
        sv = sv[:, :, 1]

    native, _ = lgbm_contributions(cal_pipe, sample)
    max_diff = float(np.abs(native - sv.values).max())
    logger.info("max |shap - lightgbm pred_contrib| = %.2e", max_diff)

    plt.figure()
    shap.plots.beeswarm(sv, max_display=20, show=False)
    plt.title("SHAP summary (top 20, log-odds)")
    plt.tight_layout()
    plt.savefig(figs / "shap_summary.png", dpi=120)
    plt.close("all")
    plt.figure()
    shap.plots.bar(sv, max_display=20, show=False)
    plt.title("Mean |SHAP| (top 20)")
    plt.tight_layout()
    plt.savefig(figs / "shap_bar.png", dpi=120)
    plt.close("all")

    pds = cal_pipe.predict_proba(sample)[:, 1]
    order = np.argsort(pds)
    picks = {
        "low": order[len(order) // 50],
        "mid": order[len(order) // 2],
        "high": order[-len(order) // 50],
    }
    examples = {}
    for label, idx in picks.items():
        plt.figure()
        shap.plots.waterfall(sv[int(idx)], max_display=12, show=False)
        plt.title(f"{label.upper()} risk applicant: PD = {pds[idx]:.3f}")
        plt.tight_layout()
        plt.savefig(figs / f"shap_waterfall_{label}.png", dpi=120)
        plt.close("all")
        examples[label] = {
            "pd": float(pds[idx]),
            "reasons": reason_codes(
                native[idx], names, 3, cat_cols, sample.iloc[int(idx)].to_dict()
            ),
        }

    mean_abs = aggregate_to_raw(np.abs(native).mean(axis=0), names, cat_cols)
    importance = mean_abs.sort_values(ascending=False)
    importance.rename("mean_abs_shap").to_csv(cfg.paths.metrics / "shap_importance_raw.csv")
    write_json(
        {"max_abs_diff_shap_vs_native": max_diff, "examples": examples},
        cfg.paths.metrics / "shap_examples.json",
    )
    logger.info("Top raw features by mean |SHAP|:\n%s", importance.head(15).to_string())
    logger.info("Example reasons: %s", examples)


if __name__ == "__main__":  # pragma: no cover
    from creditlens.config import setup_logging

    setup_logging()
    main()
