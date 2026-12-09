"""Group fairness on VAL half B (fairlearn MetricFrame) and a no-CODE_GENDER ablation."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

AGE_BINS = [-np.inf, 25, 40, 60, np.inf]
AGE_LABELS = ["<25", "25-40", "40-60", "60+"]
DI_FLAG = 0.8


def age_bucket(days_birth: pd.Series) -> pd.Series:
    """Age groups <25, 25-40, 40-60, 60+ from DAYS_BIRTH."""
    years = -pd.to_numeric(days_birth) / 365.25
    return pd.cut(years, AGE_BINS, labels=AGE_LABELS, right=False).astype(str)


def _safe_auc(y_true, y_score) -> float:
    """ROC-AUC, or NaN if only one class is present."""
    y_true = np.asarray(y_true)
    return float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan")


def group_metrics(y_true, pd_scores, approved, rejected_binary, groups: pd.Series) -> pd.DataFrame:
    """Per-group approval rate, TPR, FPR and AUC via fairlearn's MetricFrame."""
    from fairlearn.metrics import (
        MetricFrame,
        count,
        false_positive_rate,
        selection_rate,
        true_positive_rate,
    )

    y_true = np.asarray(y_true).astype(int)
    frame = MetricFrame(
        metrics={
            "n": count,
            "approval_rate": lambda yt, yp: selection_rate(yt, yp),
        },
        y_true=y_true,
        y_pred=np.asarray(approved).astype(int),
        sensitive_features=groups.to_numpy(),
    )
    # TPR / FPR treat "predicted default" (PD >= t*) as the positive prediction
    rates = MetricFrame(
        metrics={"tpr": true_positive_rate, "fpr": false_positive_rate},
        y_true=y_true,
        y_pred=np.asarray(rejected_binary).astype(int),
        sensitive_features=groups.to_numpy(),
    )
    auc = MetricFrame(
        metrics={"auc": _safe_auc},
        y_true=y_true,
        y_pred=np.asarray(pd_scores, dtype=float),
        sensitive_features=groups.to_numpy(),
    )
    out = pd.concat([frame.by_group, rates.by_group, auc.by_group], axis=1)
    out["default_rate"] = pd.Series(y_true).groupby(groups.to_numpy()).mean()
    out.index.name = "group"
    return out


def disparate_impact(approval_rates: pd.Series) -> float:
    """Min group approval rate divided by max group approval rate."""
    rates = approval_rates.dropna()
    return float(rates.min() / rates.max()) if rates.max() > 0 else float("nan")


def fairness_report(y_true, pd_scores, t_star: float, band: tuple[float, float], X: pd.DataFrame):
    """Fairness table for CODE_GENDER and age buckets, plus disparate-impact ratios."""
    pd_scores = np.asarray(pd_scores, dtype=float)
    approved = pd_scores < band[0]
    rejected_binary = pd_scores >= t_star
    tables, di = [], {}
    for attr, groups in (
        ("CODE_GENDER", X["CODE_GENDER"].astype(str).reset_index(drop=True)),
        ("age_bucket", age_bucket(X["DAYS_BIRTH"]).reset_index(drop=True)),
    ):
        t = group_metrics(y_true, pd_scores, approved, rejected_binary, groups)
        t.insert(0, "attribute", attr)
        tables.append(t.reset_index())
        di[attr] = disparate_impact(t["approval_rate"])
    return pd.concat(tables, ignore_index=True), di


def main() -> None:  # pragma: no cover - orchestration (retrains a model)
    """Fairness on VAL-B for the tuned model and for a retrain without CODE_GENDER."""
    import joblib
    from lightgbm import LGBMClassifier

    from creditlens.config import get_config
    from creditlens.features.preprocessing import build_full_pipeline
    from creditlens.models.calibrate import calibrate_pipeline, load_val_halves, selected_method
    from creditlens.models.common import (
        feature_columns,
        fit_with_early_stopping,
        load_xy,
        read_json,
        write_json,
    )
    from creditlens.models.tune import MAX_ROUNDS, to_sklearn_params

    cfg = get_config()
    thr = read_json(cfg.paths.artifacts / "threshold.json")
    band = (thr["band_low"], thr["band_high"])
    halves = load_val_halves(cfg)
    (X_a, y_a), (X_b, y_b) = halves["A"], halves["B"]

    cal_pipe = joblib.load(cfg.paths.artifacts / "calibrated_full_pipeline.joblib")
    p_with = cal_pipe.predict_proba(X_b)[:, 1]
    table_with, di_with = fairness_report(y_b, p_with, thr["t_star"], band, X_b)

    # Ablation: same tuned config, CODE_GENDER removed from the inputs
    X_tr, y_tr = load_xy("train", cfg)
    X_val, y_val = load_xy("val", cfg)
    num, cat = feature_columns(X_tr, "full", cfg)
    cat = [c for c in cat if c != "CODE_GENDER"]
    best = read_json(cfg.paths.artifacts / "best_params.json")["params"]
    model = LGBMClassifier(
        n_estimators=MAX_ROUNDS,
        random_state=cfg.random_state,
        n_jobs=-1,
        verbose=-1,
        **to_sklearn_params(best),
    )
    pipe = build_full_pipeline(model, num, cat, scale=False)
    fit_with_early_stopping(pipe, X_tr, y_tr, X_val, y_val, cfg.train.early_stopping_rounds)
    pipe_nog = calibrate_pipeline(pipe, X_a, y_a, selected_method(cfg))
    p_without = pipe_nog.predict_proba(X_b)[:, 1]
    table_without, di_without = fairness_report(y_b, p_without, thr["t_star"], band, X_b)
    joblib.dump(pipe_nog, cfg.paths.artifacts / "calibrated_full_nogender_pipeline.joblib")

    table = pd.concat(
        [table_with.assign(model="with_gender"), table_without.assign(model="without_gender")]
    )
    table.to_csv(cfg.paths.metrics / "fairness.csv", index=False)
    summary = {
        "evaluated_on": "VAL half B",
        "auc_with_gender": _safe_auc(y_b, p_with),
        "auc_without_gender": _safe_auc(y_b, p_without),
        "disparate_impact_with_gender": di_with,
        "disparate_impact_without_gender": di_without,
        "flag_threshold": DI_FLAG,
        "flags": {k: v < DI_FLAG for k, v in di_with.items()},
    }
    write_json(summary, cfg.paths.metrics / "fairness_summary.json")
    logger.info("Fairness summary: %s", summary)
    logger.info("\n%s", table.round(4).to_string(index=False))


if __name__ == "__main__":  # pragma: no cover
    from creditlens.config import setup_logging

    setup_logging()
    main()
