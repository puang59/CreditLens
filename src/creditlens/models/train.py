"""Model ladder (dummy -> logreg -> RF -> XGB -> LGBM) and imbalance study, tracked in MLflow."""

from __future__ import annotations

import argparse
import logging
import time

import mlflow
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from creditlens.config import Config, get_config, setup_logging
from creditlens.models import plots
from creditlens.models.common import (
    best_iteration,
    fit_with_early_stopping,
    load_xy,
    make_pipeline,
    setup_mlflow,
    transformed_feature_names,
)
from creditlens.models.metrics import compute_metrics

logger = logging.getLogger(__name__)


def ladder(cfg: Config) -> list[dict]:
    """Model specs for the comparison ladder."""
    rs = cfg.random_state
    m = cfg.train.models
    return [
        {"run": "dummy", "model": DummyClassifier(strategy="prior"), "fs": "full", "scale": False},
        {
            "run": "logreg",
            "model": LogisticRegression(random_state=rs, **m["logreg"]),
            "fs": "full",
            "scale": True,
        },
        {
            "run": "rf",
            "model": RandomForestClassifier(random_state=rs, **m["rf"]),
            "fs": "full",
            "scale": False,
        },
        {
            "run": "xgb",
            "model": XGBClassifier(random_state=rs, **m["xgb"]),
            "fs": "full",
            "scale": False,
        },
        {
            "run": "lgbm_app_only",
            "model": LGBMClassifier(random_state=rs, **m["lgbm"]),
            "fs": "app_only",
            "scale": False,
        },
        {
            "run": "lgbm_full",
            "model": LGBMClassifier(random_state=rs, **m["lgbm"]),
            "fs": "full",
            "scale": False,
        },
    ]


def feature_importance(model, n_features: int) -> np.ndarray | None:
    """Gain importance for boosted trees, impurity for RF, |coef| for logistic regression."""
    if isinstance(model, LGBMClassifier):
        return model.booster_.feature_importance(importance_type="gain")
    if hasattr(model, "feature_importances_"):
        return np.asarray(model.feature_importances_)
    if hasattr(model, "coef_"):
        return np.abs(model.coef_).ravel()
    return None


def run_one(
    cfg: Config,
    run_name: str,
    pipe,
    feature_set: str,
    data: dict,
    sampler=None,
    tags: dict | None = None,
    log_model: bool = True,
) -> dict:
    """Fit one pipeline on TRAIN, evaluate on VAL and log everything to MLflow."""
    X_tr, y_tr, X_val, y_val = data["X_tr"], data["y_tr"], data["X_val"], data["y_val"]
    with mlflow.start_run(run_name=run_name):
        start = time.perf_counter()
        fit_with_early_stopping(
            pipe, X_tr, y_tr, X_val, y_val, cfg.train.early_stopping_rounds, sampler=sampler
        )
        train_seconds = time.perf_counter() - start
        y_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_prob)
        names = transformed_feature_names(pipe)
        model = pipe[-1]
        mlflow.set_tags(
            {"feature_set": feature_set, "model_type": type(model).__name__, **(tags or {})}
        )
        params = {k: v for k, v in model.get_params().items() if np.isscalar(v) or v is None}
        mlflow.log_params({k: str(v)[:250] for k, v in params.items()})
        mlflow.log_params({"n_features": len(names), "n_train": len(X_tr)})
        if (bi := best_iteration(model)) is not None:
            mlflow.log_param("best_iteration", bi)
        mlflow.log_metrics({**metrics, "train_seconds": train_seconds})

        figs = cfg.paths.figures
        mlflow.log_artifact(
            str(plots.roc_pr_figure(y_val, y_prob, run_name, figs / f"roc_pr_{run_name}.png"))
        )
        imp = feature_importance(model, len(names))
        if imp is not None:
            path = figs / f"importance_{run_name}.png"
            mlflow.log_artifact(
                str(plots.importance_figure(names, imp, f"Top 30 - {run_name}", path))
            )
        if log_model:
            mlflow.sklearn.log_model(pipe, name="model", serialization_format="cloudpickle")
        run_id = mlflow.active_run().info.run_id
    logger.info(
        "%-16s AUC=%.4f PR-AUC=%.4f KS=%.4f Brier=%.4f (%d feats, %.0fs)",
        run_name,
        metrics["roc_auc"],
        metrics["pr_auc"],
        metrics["ks"],
        metrics["brier"],
        len(names),
        train_seconds,
    )
    return {
        "run": run_name,
        "feature_set": feature_set,
        "n_features": len(names),
        "train_seconds": round(train_seconds, 1),
        "run_id": run_id,
        **metrics,
    }


def imbalance_study(cfg: Config, data: dict) -> pd.DataFrame:
    """Compare no handling vs scale_pos_weight vs SMOTE on the lgbm_full config."""
    rs = cfg.random_state
    params = cfg.train.models["lgbm"]
    y_tr = data["y_tr"]
    spw = float((y_tr == 0).sum() / (y_tr == 1).sum())
    variants = [
        ("imb_none", LGBMClassifier(random_state=rs, **params), None),
        (
            "imb_scale_pos_weight",
            LGBMClassifier(random_state=rs, scale_pos_weight=spw, **params),
            None,
        ),
        # SMOTE runs on the preprocessed TRAIN matrix inside fit only (after the split,
        # after imputation/encoding); VAL is never resampled and predict never sees it.
        ("imb_smote", LGBMClassifier(random_state=rs, **params), SMOTE(random_state=rs)),
    ]
    rows = []
    for name, model, sampler in variants:
        pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
        rows.append(
            run_one(
                cfg,
                name,
                pipe,
                "full",
                data,
                sampler=sampler,
                tags={"study": "imbalance"},
                log_model=False,
            )
        )
    cols = ["run", "roc_auc", "pr_auc", "brier", "log_loss", "mean_pd", "positive_rate"]
    df = pd.DataFrame(rows)[cols]
    out = cfg.paths.metrics / "imbalance_study.csv"
    df.to_csv(out, index=False)
    logger.info("Imbalance study saved to %s\n%s", out, df.to_string(index=False))
    return df


def main(only: list[str] | None = None, skip_imbalance: bool = False) -> pd.DataFrame:
    """Run the model ladder and the imbalance study; save model_comparison.csv."""
    cfg = get_config()
    setup_mlflow(cfg)
    X_tr, y_tr = load_xy("train", cfg)
    X_val, y_val = load_xy("val", cfg)
    data = {"X_tr": X_tr, "y_tr": y_tr, "X_val": X_val, "y_val": y_val}
    logger.info("Train %s (%.2f%% default), val %s", X_tr.shape, 100 * y_tr.mean(), X_val.shape)

    rows = []
    for spec in ladder(cfg):
        if only and spec["run"] not in only:
            continue
        pipe = make_pipeline(spec["model"], X_tr, spec["fs"], spec["scale"])
        rows.append(run_one(cfg, spec["run"], pipe, spec["fs"], data))
    comparison = pd.DataFrame(rows)
    if not comparison.empty:
        cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
        out = cfg.paths.metrics / "model_comparison.csv"
        if only and out.exists():
            prev = pd.read_csv(out)
            comparison = pd.concat([prev[~prev["run"].isin(comparison["run"])], comparison])
        comparison.to_csv(out, index=False)
        logger.info("Model comparison saved to %s", out)
    if not skip_imbalance:
        imbalance_study(cfg, data)
    return comparison


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", help="subset of ladder run names")
    parser.add_argument("--skip-imbalance", action="store_true")
    args = parser.parse_args()
    main(args.only, args.skip_imbalance)
