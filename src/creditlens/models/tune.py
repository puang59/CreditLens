"""Optuna search for LightGBM (5-fold CV on TRAIN), refit on TRAIN and register in MLflow."""

from __future__ import annotations

import argparse
import logging
import time

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

from creditlens.config import Config, get_config, setup_logging
from creditlens.features.engineering import add_engineered_features
from creditlens.features.preprocessing import build_preprocessor
from creditlens.models.common import (
    best_iteration,
    feature_columns,
    fit_with_early_stopping,
    load_xy,
    make_pipeline,
    read_json,
    setup_mlflow,
    write_json,
)
from creditlens.models.metrics import compute_metrics

logger = logging.getLogger(__name__)

MAX_ROUNDS = 5000
# native LightGBM name -> LGBMClassifier (sklearn API) name
SKLEARN_NAMES = {
    "feature_fraction": "colsample_bytree",
    "bagging_fraction": "subsample",
    "bagging_freq": "subsample_freq",
    "min_child_samples": "min_child_samples",
    "num_leaves": "num_leaves",
    "learning_rate": "learning_rate",
    "reg_alpha": "reg_alpha",
    "reg_lambda": "reg_lambda",
}


# The search space from the project brief (native LightGBM names)
SEARCH_SPACE: dict[str, optuna.distributions.BaseDistribution] = {
    "num_leaves": optuna.distributions.IntDistribution(16, 256, log=True),
    "learning_rate": optuna.distributions.FloatDistribution(0.01, 0.1, log=True),
    "min_child_samples": optuna.distributions.IntDistribution(20, 300),
    "feature_fraction": optuna.distributions.FloatDistribution(0.5, 1.0),
    "bagging_fraction": optuna.distributions.FloatDistribution(0.5, 1.0),
    "bagging_freq": optuna.distributions.IntDistribution(1, 7),
    "reg_alpha": optuna.distributions.FloatDistribution(1e-3, 10.0, log=True),
    "reg_lambda": optuna.distributions.FloatDistribution(1e-3, 10.0, log=True),
}
PARENT_RUN_NAME = "optuna_lgbm_full"
STUDY_NAME = "lgbm_full_optuna"


def suggest_params(trial: optuna.Trial) -> dict:
    """Sample one point from SEARCH_SPACE."""
    out = {}
    for name, dist in SEARCH_SPACE.items():
        if isinstance(dist, optuna.distributions.IntDistribution):
            out[name] = trial.suggest_int(name, dist.low, dist.high, log=dist.log)
        else:
            out[name] = trial.suggest_float(name, dist.low, dist.high, log=dist.log)
    return out


def parse_params(raw: dict[str, str]) -> dict:
    """Cast MLflow's string params back to the types in SEARCH_SPACE."""
    return {
        name: (
            int(raw[name])
            if isinstance(dist, optuna.distributions.IntDistribution)
            else float(raw[name])
        )
        for name, dist in SEARCH_SPACE.items()
    }


def sqlite_uri(uri: str, cfg: Config) -> str:
    """Resolve a relative sqlite:/// URI against the project root."""
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        return f"sqlite:///{(cfg.root / uri[len('sqlite:///'):]).as_posix()}"
    return uri


def find_parent_run_id(experiment_id: str) -> str | None:
    """Return the most recent Optuna parent run, so a resumed search logs under it."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.mlflow.runName = '{PARENT_RUN_NAME}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    return None if runs.empty else str(runs.iloc[0]["run_id"])


def recover_trials(study: optuna.Study, experiment_id: str, parent_run_id: str) -> int:
    """Rebuild finished trials from the MLflow child runs of an interrupted search."""
    runs = mlflow.search_runs(
        experiment_ids=[experiment_id],
        filter_string=f"tags.mlflow.parentRunId = '{parent_run_id}'",
        output_format="list",
    )
    finished = [r for r in runs if r.data.tags.get("state") in {"complete", "pruned"}]
    finished.sort(key=lambda r: r.info.run_name)
    for run in finished:
        params = parse_params(run.data.params)
        metrics = run.data.metrics
        if run.data.tags["state"] == "complete":
            trial = optuna.trial.create_trial(
                params=params,
                distributions=SEARCH_SPACE,
                value=metrics["cv_auc"],
                intermediate_values={4: metrics["cv_auc"]},
                user_attrs={"mean_best_iteration": metrics.get("mean_best_iteration")},
                state=optuna.trial.TrialState.COMPLETE,
            )
        else:
            step = int(metrics["folds_run"]) - 1
            trial = optuna.trial.create_trial(
                params=params,
                distributions=SEARCH_SPACE,
                intermediate_values={step: metrics["cv_auc_partial"]},
                state=optuna.trial.TrialState.PRUNED,
            )
        study.add_trial(trial)
    logger.info("Recovered %d finished trials from MLflow run %s", len(finished), parent_run_id)
    return len(finished)


def to_sklearn_params(native: dict) -> dict:
    """Translate native LightGBM parameter names to LGBMClassifier keyword names."""
    return {SKLEARN_NAMES[k]: v for k, v in native.items() if k in SKLEARN_NAMES}


def build_folds(X, y, cfg: Config) -> list[tuple[lgb.Dataset, lgb.Dataset]]:
    """Preprocess each CV fold once (fit on the fold's train part) and bin it for LightGBM."""
    num_cols, cat_cols = feature_columns(X, "full", cfg)
    Xe = add_engineered_features(X)
    skf = StratifiedKFold(cfg.train.cv_folds, shuffle=True, random_state=cfg.random_state)
    folds = []
    for i, (tr, va) in enumerate(skf.split(Xe, y)):
        pre = build_preprocessor(num_cols, cat_cols, scale=False)
        Xt = pre.fit_transform(Xe.iloc[tr])
        Xv = pre.transform(Xe.iloc[va])
        dtr = lgb.Dataset(Xt, y.iloc[tr].to_numpy(), free_raw_data=False, params={"verbose": -1})
        dva = lgb.Dataset(Xv, y.iloc[va].to_numpy(), reference=dtr, free_raw_data=False)
        folds.append((dtr.construct(), dva.construct()))
        logger.info("fold %d prepared: train %s, valid %s", i, Xt.shape, Xv.shape)
    return folds


def make_objective(folds, cfg: Config):
    """Optuna objective: mean CV ROC-AUC, reported per fold so the MedianPruner can stop early."""

    def objective(trial: optuna.Trial) -> float:
        params = {
            **suggest_params(trial),
            "objective": "binary",
            "metric": "auc",
            "verbosity": -1,
            "seed": cfg.random_state,
            "num_threads": -1,
        }
        aucs, iters = [], []
        start = time.perf_counter()
        with mlflow.start_run(run_name=f"trial_{trial.number:03d}", nested=True):
            mlflow.log_params(trial.params)
            for k, (dtr, dva) in enumerate(folds):
                booster = lgb.train(
                    params,
                    dtr,
                    num_boost_round=MAX_ROUNDS,
                    valid_sets=[dva],
                    callbacks=[lgb.early_stopping(cfg.train.early_stopping_rounds, verbose=False)],
                )
                aucs.append(booster.best_score["valid_0"]["auc"])
                iters.append(booster.best_iteration)
                trial.report(float(np.mean(aucs)), step=k)
                if trial.should_prune():
                    mlflow.set_tag("state", "pruned")
                    mlflow.log_metrics({"cv_auc_partial": float(np.mean(aucs)), "folds_run": k + 1})
                    raise optuna.TrialPruned()
            cv_auc = float(np.mean(aucs))
            trial.set_user_attr("best_iterations", iters)
            mlflow.set_tag("state", "complete")
            mlflow.log_metrics(
                {
                    "cv_auc": cv_auc,
                    "cv_auc_std": float(np.std(aucs)),
                    "mean_best_iteration": float(np.mean(iters)),
                    "seconds": time.perf_counter() - start,
                }
            )
        logger.info("trial %d: cv_auc=%.4f iters=%s", trial.number, cv_auc, iters)
        return cv_auc

    return objective


def refit_and_register(cfg: Config, best_native: dict) -> dict:
    """Refit the best config on TRAIN with early stopping on VAL and register it."""
    X_tr, y_tr = load_xy("train", cfg)
    X_val, y_val = load_xy("val", cfg)
    model = LGBMClassifier(
        n_estimators=MAX_ROUNDS,
        random_state=cfg.random_state,
        n_jobs=-1,
        verbose=-1,
        **to_sklearn_params(best_native),
    )
    pipe = make_pipeline(model, X_tr, "full", scale=False)
    name = cfg.train.mlflow.registered_model_name
    with mlflow.start_run(run_name="lgbm_full_tuned") as run:
        fit_with_early_stopping(pipe, X_tr, y_tr, X_val, y_val, cfg.train.early_stopping_rounds)
        y_prob = pipe.predict_proba(X_val)[:, 1]
        metrics = compute_metrics(y_val, y_prob)
        mlflow.set_tags({"feature_set": "full", "model_type": "LGBMClassifier", "tuned": "true"})
        mlflow.log_params({**best_native, "best_iteration": best_iteration(pipe[-1])})
        mlflow.log_metrics(metrics)
        info = mlflow.sklearn.log_model(
            pipe, name="model", registered_model_name=name, serialization_format="cloudpickle"
        )
        version = info.registered_model_version
    joblib.dump(pipe, cfg.paths.artifacts / "tuned_full_pipeline.joblib")
    result = {
        "run_id": run.info.run_id,
        "registered_model": name,
        "version": int(version),
        "best_iteration": best_iteration(pipe[-1]),
        "val_metrics": metrics,
    }
    write_json(result, cfg.paths.artifacts / "tuned_model.json")
    logger.info("Registered %s v%s; VAL AUC=%.4f", name, version, metrics["roc_auc"])
    return result


def main(n_trials: int | None = None, refit_only: bool = False, resume: bool = False) -> None:
    """Run the Optuna study, save best params, refit and register the tuned model."""
    cfg = get_config()
    setup_mlflow(cfg)
    best_path = cfg.paths.artifacts / "best_params.json"
    if not refit_only:
        X_tr, y_tr = load_xy("train", cfg)
        folds = build_folds(X_tr, y_tr, cfg)
        del X_tr
        exp_id = mlflow.get_experiment_by_name(cfg.train.mlflow.experiment_name).experiment_id
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=cfg.random_state),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=0),
            study_name=STUDY_NAME,
            storage=sqlite_uri(cfg.train.optuna_storage, cfg),
            load_if_exists=True,
        )
        parent_id = find_parent_run_id(exp_id) if resume else None
        if parent_id and not study.trials:
            recover_trials(study, exp_id, parent_id)
        target = n_trials or cfg.train.optuna_trials
        remaining = max(target - len(study.trials), 0)
        logger.info("Study has %d trials; running %d more", len(study.trials), remaining)
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        run_kwargs = {"run_id": parent_id} if parent_id else {"run_name": PARENT_RUN_NAME}
        with mlflow.start_run(**run_kwargs):
            mlflow.set_tag("study", "optuna")
            if remaining:
                study.optimize(make_objective(folds, cfg), n_trials=remaining)
            mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
            mlflow.log_metric("best_cv_auc", study.best_value)
        n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
        write_json(
            {
                "params": study.best_params,
                "cv_auc": study.best_value,
                "n_trials": len(study.trials),
                "n_pruned": n_pruned,
                "best_trial": study.best_trial.number,
                "cv_best_iterations": study.best_trial.user_attrs.get("best_iterations")
                or study.best_trial.user_attrs.get("mean_best_iteration"),
            },
            best_path,
        )
        logger.info(
            "Best CV AUC %.4f (%d trials, %d pruned)", study.best_value, len(study.trials), n_pruned
        )
    best = read_json(best_path)["params"]
    refit_and_register(cfg, best)


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=None)
    parser.add_argument("--refit-only", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="continue the last search logged in MLflow"
    )
    args = parser.parse_args()
    main(args.trials, args.refit_only, args.resume)
