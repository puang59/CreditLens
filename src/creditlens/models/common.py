"""Shared helpers for the modelling phases: data access, feature sets, fitting, MLflow."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from creditlens.config import Config, get_config
from creditlens.data.split import load_split
from creditlens.features.preprocessing import build_full_pipeline, infer_columns

logger = logging.getLogger(__name__)

SQL_PREFIXES = ("bureau_", "prev_", "inst_")
FEATURE_SETS = ("app_only", "full")


def load_xy(split: str, cfg: Config | None = None) -> tuple[pd.DataFrame, pd.Series]:
    """Load features_full rows for a split, returning (X, y) with ID kept in X."""
    cfg = cfg or get_config()
    df = load_split(split)
    y = df.pop(cfg.data.target).astype(int)
    return df, y


def is_sql_feature(col: str) -> bool:
    """True if a column comes from the bureau / previous-app / installment aggregates."""
    return col.startswith(SQL_PREFIXES)


def feature_columns(
    X: pd.DataFrame, feature_set: str, cfg: Config | None = None
) -> tuple[list[str], list[str]]:
    """Numeric and categorical model columns for 'app_only' or 'full'."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    cfg = cfg or get_config()
    exclude = [cfg.data.id_col, cfg.data.target, *cfg.train.drop_cols]
    if feature_set == "app_only":
        exclude += [c for c in X.columns if is_sql_feature(c)]
    return infer_columns(X, exclude=exclude)


def fit_with_early_stopping(
    pipe: Pipeline,
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_val: pd.DataFrame | None = None,
    y_val: pd.Series | None = None,
    early_stopping_rounds: int | None = None,
    sampler=None,
    monotone: dict[str, int] | None = None,
    monotone_method: str = "intermediate",
) -> Pipeline:
    """Fit preprocessing on train only, then the model (with optional early stopping on val)."""
    pre, model = pipe[:-1], pipe[-1]
    Xt = pre.fit_transform(X_tr, y_tr)
    if monotone:
        vector = monotone_vector(list(pre[-1].get_feature_names_out()), monotone)
        model.set_params(monotone_constraints=vector, monotone_constraints_method=monotone_method)
    yt = np.asarray(y_tr)
    if sampler is not None:
        Xt, yt = sampler.fit_resample(Xt, yt)
    name = type(model).__name__
    use_es = (
        early_stopping_rounds and X_val is not None and name in ("LGBMClassifier", "XGBClassifier")
    )
    if use_es:
        Xv = pre.transform(X_val)
        if name == "LGBMClassifier":
            import lightgbm as lgb

            # Monitor AUC only: with class weighting, logloss worsens from the first rounds
            # and would otherwise trigger early stopping almost immediately.
            model.set_params(metric="auc")
            model.fit(
                Xt,
                yt,
                eval_X=(Xv,),
                eval_y=(np.asarray(y_val),),
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds, first_metric_only=True, verbose=False)
                ],
            )
        else:
            model.set_params(early_stopping_rounds=early_stopping_rounds, eval_metric="auc")
            model.fit(Xt, yt, eval_set=[(Xv, np.asarray(y_val))], verbose=False)
    else:
        model.fit(Xt, yt)
    return pipe


def monotone_vector(feature_names: list[str], constraints: dict[str, int]) -> list[int]:
    """Per-column LightGBM monotone constraints; only plain numeric columns can be constrained."""
    unknown = set(constraints) - {n.removeprefix("num__") for n in feature_names}
    if unknown:
        raise ValueError(f"monotone constraints for unknown features: {sorted(unknown)}")
    return [
        constraints.get(n.removeprefix("num__"), 0) if n.startswith("num__") else 0
        for n in feature_names
    ]


def make_pipeline(model, X: pd.DataFrame, feature_set: str, scale: bool) -> Pipeline:
    """Build the engineering -> preprocessing -> model pipeline for a feature set."""
    num_cols, cat_cols = feature_columns(X, feature_set)
    return build_full_pipeline(model, num_cols, cat_cols, scale=scale)


def transformed_feature_names(pipe: Pipeline) -> list[str]:
    """Feature names after the preprocessing step."""
    return list(pipe.named_steps["preprocess"].get_feature_names_out())


def best_iteration(model) -> int | None:
    """Best boosting round found by early stopping, if any."""
    for attr in ("best_iteration_", "best_iteration"):
        val = getattr(model, attr, None)
        if isinstance(val, int | np.integer) and val > 0:
            return int(val)
    return None


def underlying_model(pipe: Pipeline):
    """The raw (uncalibrated) estimator inside a possibly calibrated pipeline."""
    model = pipe[-1]
    if hasattr(model, "calibrated_classifiers_"):  # CalibratedClassifierCV
        est = model.calibrated_classifiers_[0].estimator
        return getattr(est, "estimator", est)  # unwrap FrozenEstimator
    return model


def setup_mlflow(cfg: Config | None = None) -> str:
    """Point MLflow at the sqlite backend and return the experiment id."""
    import mlflow

    cfg = cfg or get_config()
    mcfg = cfg.train.mlflow
    uri = mcfg.tracking_uri
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        uri = f"sqlite:///{(cfg.root / uri[len('sqlite:///'):]).as_posix()}"
    mlflow.set_tracking_uri(uri)
    exp = mlflow.get_experiment_by_name(mcfg.experiment_name)
    if exp is None:
        artifact_root = (cfg.root / mcfg.artifact_root).resolve().as_uri()
        exp_id = mlflow.create_experiment(mcfg.experiment_name, artifact_location=artifact_root)
    else:
        exp_id = exp.experiment_id
    mlflow.set_experiment(experiment_id=exp_id)
    return exp_id


def write_json(obj: dict, path: Path) -> None:
    """Write a dict as pretty JSON, creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=float) + "\n")


def read_json(path: Path) -> dict:
    """Read a JSON file."""
    return json.loads(Path(path).read_text())
