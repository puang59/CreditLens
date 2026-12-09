"""Tests for the training, tuning, calibration and final-eval helpers on synthetic data."""

from __future__ import annotations

import mlflow
import numpy as np
import optuna
import pandas as pd
import pytest
from imblearn.over_sampling import SMOTE
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from creditlens.config import Paths, get_config
from creditlens.models import train, tune
from creditlens.models.calibrate import (
    calibrate_pipeline,
    pick_method,
    split_val_halves,
    underlying_model,
)
from creditlens.models.common import (
    best_iteration,
    feature_columns,
    fit_with_early_stopping,
    make_pipeline,
    read_json,
    transformed_feature_names,
    write_json,
)


def synthetic(n: int, seed: int) -> tuple[pd.DataFrame, pd.Series]:
    """Small application-like frame with a learnable default signal."""
    rng = np.random.default_rng(seed)
    ext = rng.random(n)
    X = pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(n) + seed * 100_000,
            "EXT_SOURCE_2": ext,
            "AMT_CREDIT": rng.uniform(1e4, 1e6, n),
            "AMT_INCOME_TOTAL": rng.uniform(2e4, 3e5, n),
            "AMT_ANNUITY": rng.uniform(1e3, 5e4, n),
            "DAYS_BIRTH": -rng.integers(7000, 25000, n),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner", "State servant"], n),
            "bureau_debt_ratio": rng.random(n),
        }
    )
    logit = -2.5 + 3.0 * (0.5 - ext) + 0.8 * X["bureau_debt_ratio"]
    y = pd.Series((rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int))
    return X, y


@pytest.fixture(scope="module")
def data():
    X_tr, y_tr = synthetic(1500, 1)
    X_val, y_val = synthetic(600, 2)
    return {"X_tr": X_tr, "y_tr": y_tr, "X_val": X_val, "y_val": y_val}


@pytest.fixture
def tmp_cfg(tmp_path, monkeypatch):
    """Config copy writing to tmp paths, with MLflow tracking in a tmp sqlite DB."""
    cfg = get_config().model_copy(deep=True)
    cfg.data.paths = Paths(
        raw=tmp_path / "raw",
        interim=tmp_path / "interim",
        processed=tmp_path / "processed",
        artifacts=tmp_path / "artifacts",
        reports=tmp_path / "reports",
    )
    for p in (cfg.paths.figures, cfg.paths.metrics, cfg.paths.artifacts):
        p.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path / 'mlflow.db'}")
    exp = mlflow.create_experiment("t", artifact_location=(tmp_path / "mlruns").as_uri())
    mlflow.set_experiment(experiment_id=exp)
    yield cfg
    mlflow.set_tracking_uri(None)


def test_feature_sets(data):
    num_full, cat = feature_columns(data["X_tr"], "full")
    num_app, _ = feature_columns(data["X_tr"], "app_only")
    assert "bureau_debt_ratio" in num_full and "bureau_debt_ratio" not in num_app
    assert "SK_ID_CURR" not in num_full
    assert "CREDIT_INCOME_RATIO" in num_full
    assert cat == ["NAME_INCOME_TYPE"]
    with pytest.raises(ValueError):
        feature_columns(data["X_tr"], "bogus")


@pytest.mark.parametrize(
    "model",
    [
        LGBMClassifier(n_estimators=300, learning_rate=0.1, verbose=-1, random_state=0),
        XGBClassifier(n_estimators=300, learning_rate=0.1, random_state=0),
    ],
)
def test_early_stopping_on_val(data, model):
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
    fit_with_early_stopping(pipe, data["X_tr"], data["y_tr"], data["X_val"], data["y_val"], 10)
    assert best_iteration(pipe[-1]) is not None
    p = pipe.predict_proba(data["X_val"])[:, 1]
    assert p.shape == (len(data["X_val"]),)
    assert len(transformed_feature_names(pipe)) > data["X_tr"].shape[1]


def test_smote_resamples_train_only(data):
    model = LGBMClassifier(n_estimators=30, verbose=-1, random_state=0)
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)

    class Recorder(SMOTE):
        def fit_resample(self, X, y):
            Xr, yr = super().fit_resample(X, y)
            self.seen = (len(X), len(Xr), float(np.mean(yr)))
            return Xr, yr

    sampler = Recorder(random_state=0)
    fit_with_early_stopping(pipe, data["X_tr"], data["y_tr"], sampler=sampler)
    n_in, n_out, pos_rate = sampler.seen
    assert n_in == len(data["X_tr"]) and n_out > n_in
    assert pos_rate == pytest.approx(0.5)
    assert best_iteration(LogisticRegression()) is None


def test_ladder_and_importance(data):
    specs = train.ladder(get_config())
    assert [s["run"] for s in specs] == [
        "dummy",
        "logreg",
        "rf",
        "xgb",
        "lgbm_app_only",
        "lgbm_full",
    ]
    lr = LogisticRegression(max_iter=200).fit(np.random.rand(50, 3), [0, 1] * 25)
    assert train.feature_importance(lr, 3).shape == (3,)
    assert train.feature_importance(specs[0]["model"], 0) is None


def test_run_one_logs_to_mlflow(data, tmp_cfg):
    model = LGBMClassifier(n_estimators=50, verbose=-1, random_state=0)
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
    row = train.run_one(tmp_cfg, "unit_lgbm", pipe, "full", data, log_model=False)
    assert 0.5 < row["roc_auc"] <= 1.0
    assert (tmp_cfg.paths.figures / "roc_pr_unit_lgbm.png").exists()
    run = mlflow.get_run(row["run_id"])
    assert run.data.tags["feature_set"] == "full"
    assert "roc_auc" in run.data.metrics


def test_tune_objective_runs_and_prunes(data, tmp_cfg):
    tmp_cfg.train.cv_folds = 2
    tmp_cfg.train.early_stopping_rounds = 5
    folds = tune.build_folds(data["X_tr"], data["y_tr"], tmp_cfg)
    assert len(folds) == 2
    tune.MAX_ROUNDS, old = 30, tune.MAX_ROUNDS
    try:
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=0)
        )
        with mlflow.start_run(run_name="parent"):
            study.optimize(tune.make_objective(folds, tmp_cfg), n_trials=2)
    finally:
        tune.MAX_ROUNDS = old
    assert 0.5 < study.best_value <= 1.0
    params = tune.to_sklearn_params(study.best_params)
    assert {"colsample_bytree", "subsample", "subsample_freq"} <= set(params)
    fixed = optuna.trial.FixedTrial(
        {
            "num_leaves": 31,
            "learning_rate": 0.05,
            "min_child_samples": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1,
        }
    )
    assert tune.suggest_params(fixed)["num_leaves"] == 31


def test_calibration_wraps_frozen_model(data):
    model = LGBMClassifier(n_estimators=50, verbose=-1, random_state=0)
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
    fit_with_early_stopping(pipe, data["X_tr"], data["y_tr"])
    cal = calibrate_pipeline(pipe, data["X_val"], data["y_val"])
    assert isinstance(cal[-1], CalibratedClassifierCV)
    assert len(cal[-1].calibrated_classifiers_) == 1
    assert underlying_model(cal) is pipe[-1]
    raw = pipe.predict_proba(data["X_val"])[:, 1]
    calibrated = cal.predict_proba(data["X_val"])[:, 1]
    # isotonic is monotone: ranking (and so AUC) cannot get worse than ties allow
    assert np.corrcoef(pd.Series(raw).rank(), pd.Series(calibrated).rank())[0, 1] > 0.95
    assert abs(calibrated.mean() - data["y_val"].mean()) < 0.01


def test_sigmoid_and_no_calibration(data):
    model = LGBMClassifier(n_estimators=50, verbose=-1, random_state=0)
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
    fit_with_early_stopping(pipe, data["X_tr"], data["y_tr"])
    raw = pipe.predict_proba(data["X_val"])[:, 1]

    sig = calibrate_pipeline(pipe, data["X_val"], data["y_val"], "sigmoid")
    assert sig[-1].method == "sigmoid"
    assert underlying_model(sig) is pipe[-1]
    # Platt scaling is strictly monotone, so the ranking is unchanged
    np.testing.assert_array_equal(
        np.argsort(raw, kind="stable"),
        np.argsort(sig.predict_proba(data["X_val"])[:, 1], kind="stable"),
    )

    none = calibrate_pipeline(pipe, data["X_val"], data["y_val"], "none")
    assert none[-1] is pipe[-1]
    np.testing.assert_allclose(none.predict_proba(data["X_val"])[:, 1], raw)


def test_pick_method_prefers_lowest_brier_then_earlier():
    assert pick_method({"isotonic": {"brier": 0.07}, "sigmoid": {"brier": 0.06}}) == "sigmoid"
    assert pick_method({"isotonic": {"brier": 0.0600001}, "none": {"brier": 0.06}}) == "isotonic"


def test_split_val_halves_stratified(data):
    halves = split_val_halves(data["X_val"]["SK_ID_CURR"], data["y_val"], 42)
    assert set(halves["half"]) == {"A", "B"}
    assert len(halves) == len(data["X_val"])
    assert halves["id"].is_unique


def test_json_roundtrip(tmp_path):
    path = tmp_path / "a" / "b.json"
    write_json({"x": np.float32(1.5)}, path)
    assert read_json(path) == {"x": 1.5}
    assert path.read_text().endswith("\n")


def test_monotone_vector_maps_numeric_columns_only():
    from creditlens.models.common import monotone_vector

    names = ["num__AMT_INCOME_TOTAL", "num__missingindicator_EXT_SOURCE_1", "cat__X_a", "num__B"]
    assert monotone_vector(names, {"AMT_INCOME_TOTAL": -1, "B": 1}) == [-1, 0, 0, 1]
    with pytest.raises(ValueError, match="TYPO"):
        monotone_vector(names, {"TYPO": 1})


def test_monotone_constraint_is_respected(data):
    model = LGBMClassifier(n_estimators=60, verbose=-1, random_state=0)
    pipe = make_pipeline(model, data["X_tr"], "full", scale=False)
    # income also feeds the two ratio features, so all three need a direction
    monotone = {"AMT_INCOME_TOTAL": -1, "CREDIT_INCOME_RATIO": 1, "ANNUITY_INCOME_RATIO": 1}
    fit_with_early_stopping(pipe, data["X_tr"], data["y_tr"], monotone=monotone)
    X = data["X_val"]
    base = pipe.predict_proba(X)[:, 1]
    richer = pipe.predict_proba(X.assign(AMT_INCOME_TOTAL=X["AMT_INCOME_TOTAL"] * 3))[:, 1]
    assert np.all(richer <= base + 1e-12)
