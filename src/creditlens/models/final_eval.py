"""Final, one-time evaluation of the champion model on the LOCKED test split."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime

import joblib
import mlflow
import numpy as np
from mlflow import MlflowClient

from creditlens.config import get_config, setup_logging
from creditlens.models import plots
from creditlens.models.calibrate import selected_method
from creditlens.models.common import load_xy, read_json, setup_mlflow, underlying_model, write_json
from creditlens.models.metrics import DEFAULT_CI_METRICS, bootstrap_ci, compute_metrics
from creditlens.models.threshold import confusion_at, decide_many, threshold_report

logger = logging.getLogger(__name__)
CHAMPION_ALIAS = "champion"


def pct_reduction(base: float, new: float) -> float:
    """Percentage reduction from base to new (0 if base is 0)."""
    return 100 * (base - new) / base if base else 0.0


def evaluate(y, p_cal, p_raw, thr: dict, n_boot: int, seed: int) -> dict:
    """Metrics, CIs, confusion matrix at t*, decision mix and cost vs the t=0.5 baseline."""
    c_fn, c_fp = thr["c_fn"], thr["c_fp"]
    at_star = threshold_report(y, p_cal, thr["t_star"], c_fn, c_fp)
    at_half = threshold_report(y, p_cal, 0.5, c_fn, c_fp)
    decisions = decide_many(p_cal, (thr["band_low"], thr["band_high"]))
    mix = {d: float(np.mean(decisions == d)) for d in ("APPROVE", "REVIEW", "REJECT")}
    default_rate_by_decision = {
        d: float(np.asarray(y)[decisions == d].mean()) if np.any(decisions == d) else None
        for d in ("APPROVE", "REVIEW", "REJECT")
    }
    return {
        "metrics_calibrated": compute_metrics(y, p_cal),
        "metrics_uncalibrated": compute_metrics(y, p_raw),
        "ci_95": bootstrap_ci(y, p_cal, DEFAULT_CI_METRICS, n_boot=n_boot, seed=seed),
        "confusion_at_t_star": confusion_at(y, p_cal, thr["t_star"]),
        "at_t_star": at_star,
        "at_t_0_5": at_half,
        "cost_reduction_vs_0_5_pct": pct_reduction(
            at_half["expected_cost"], at_star["expected_cost"]
        ),
        "decision_mix": mix,
        "default_rate_by_decision": default_rate_by_decision,
    }


def main(force: bool = False) -> dict:
    """Score TEST exactly once, save test_metrics.json and set the champion alias."""
    cfg = get_config()
    out_path = cfg.paths.metrics / "test_metrics.json"
    if out_path.exists() and not force:
        raise RuntimeError(
            f"{out_path} exists: the locked test set has already been scored. "
            "Re-scoring invites tuning on TEST; pass --force only for a reproducibility rerun."
        )
    setup_mlflow(cfg)
    tuned = read_json(cfg.paths.artifacts / "tuned_model.json")
    name, version = tuned["registered_model"], tuned["version"]
    registered = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    cal_pipe = joblib.load(cfg.paths.artifacts / "calibrated_full_pipeline.joblib")
    thr = read_json(cfg.paths.artifacts / "threshold.json")

    X_test, y_test = load_xy("test", cfg)
    p_raw = registered.predict_proba(X_test)[:, 1]
    p_check = underlying_model(cal_pipe).predict_proba(cal_pipe[:-1].transform(X_test))[:, 1]
    if not np.allclose(p_raw, p_check, atol=1e-9):
        raise RuntimeError("calibrated pipeline does not wrap the registered model version")
    p_cal = cal_pipe.predict_proba(X_test)[:, 1]

    result = {
        "model": f"{name} v{version}",
        "scored_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "n_test": int(len(y_test)),
        "threshold": thr,
        **evaluate(y_test, p_cal, p_raw, thr, n_boot=1000, seed=cfg.random_state),
    }
    write_json(result, out_path)
    figs = cfg.paths.figures
    plots.roc_pr_figure(y_test, p_cal, "TEST (calibrated)", figs / "roc_pr_test.png")
    plots.reliability_figure(
        {"uncalibrated": (y_test, p_raw), f"served ({selected_method(cfg)})": (y_test, p_cal)},
        figs / "reliability_test.png",
        "Reliability on TEST (10 quantile bins)",
    )
    MlflowClient().set_registered_model_alias(name, CHAMPION_ALIAS, str(version))
    with mlflow.start_run(run_name="final_test_evaluation"):
        mlflow.set_tags({"stage": "final_eval", "model": result["model"]})
        mlflow.log_metrics({f"test_{k}": v for k, v in result["metrics_calibrated"].items()})
        mlflow.log_artifact(str(out_path))
    m, ci = result["metrics_calibrated"], result["ci_95"]
    logger.info(
        "TEST AUC %.4f [%.4f, %.4f], PR-AUC %.4f, KS %.4f, Brier %.4f; cost -%.1f%% vs t=0.5; "
        "alias '%s' -> v%s",
        m["roc_auc"],
        ci["roc_auc"]["lower"],
        ci["roc_auc"]["upper"],
        m["pr_auc"],
        m["ks"],
        m["brier"],
        result["cost_reduction_vs_0_5_pct"],
        CHAMPION_ALIAS,
        version,
    )
    return result


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="re-score TEST (reproducibility only)")
    main(parser.parse_args().force)
