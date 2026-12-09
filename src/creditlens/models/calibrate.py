"""Calibration of the tuned model: candidates fit on VAL half A, compared and chosen on VAL half B."""

from __future__ import annotations

import logging

import joblib
import mlflow
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from creditlens.config import Config, get_config, setup_logging
from creditlens.models import plots
from creditlens.models.common import (  # noqa: F401  (underlying_model re-exported)
    load_xy,
    read_json,
    setup_mlflow,
    underlying_model,
    write_json,
)
from creditlens.models.metrics import compute_metrics

logger = logging.getLogger(__name__)

HALVES_FILE = "val_halves.parquet"


def _sklearn_at_least(major: int, minor: int) -> bool:
    """True if the installed scikit-learn is >= major.minor."""
    parts = sklearn.__version__.split(".")
    return (int(parts[0]), int(parts[1])) >= (major, minor)


NO_CALIBRATION = "none"
CALIBRATION_FILE = "calibration.json"


def make_calibrator(fitted_estimator, method: str = "isotonic") -> CalibratedClassifierCV:
    """Calibrator ('isotonic' or 'sigmoid') around an already-fitted estimator."""
    if _sklearn_at_least(1, 6):
        from sklearn.frozen import FrozenEstimator

        return CalibratedClassifierCV(FrozenEstimator(fitted_estimator), method=method)
    return CalibratedClassifierCV(fitted_estimator, method=method, cv="prefit")  # pragma: no cover


def calibrate_pipeline(
    pipe: Pipeline, X: pd.DataFrame, y: pd.Series, method: str = "isotonic"
) -> Pipeline:
    """Return engineering -> preprocessing -> calibrated(model), calibrated on (X, y)."""
    if method == NO_CALIBRATION:
        return Pipeline(list(pipe.steps))
    Xt = pipe[:-1].transform(X)
    cal = make_calibrator(pipe[-1], method).fit(Xt, np.asarray(y))
    return Pipeline([*pipe.steps[:-1], ("model", cal)])


def selected_method(cfg: Config | None = None) -> str:
    """The calibration method chosen by the last `calibrate` run (isotonic if none yet)."""
    cfg = cfg or get_config()
    path = cfg.paths.metrics / CALIBRATION_FILE
    return read_json(path)["selected"] if path.exists() else "isotonic"


def pick_method(candidates: dict[str, dict]) -> str:
    """Lowest Brier score wins; ties go to the simpler option (earlier in the list)."""
    return min(candidates, key=lambda m: round(candidates[m]["brier"], 6))


def split_val_halves(ids: pd.Series, y: pd.Series, random_state: int) -> pd.DataFrame:
    """Stratified 50/50 split of VAL into halves 'A' (calibrate) and 'B' (assess / threshold)."""
    a, b = train_test_split(
        pd.DataFrame({"id": ids.to_numpy(), "y": y.to_numpy()}),
        test_size=0.5,
        stratify=y,
        random_state=random_state,
    )
    return pd.concat([a.assign(half="A"), b.assign(half="B")])[["id", "half"]]


def load_val_halves(cfg: Config | None = None) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Return {'A': (X, y), 'B': (X, y)} for the persisted VAL halves."""
    cfg = cfg or get_config()
    X, y = load_xy("val", cfg)
    halves = pd.read_parquet(cfg.paths.processed / HALVES_FILE)
    out = {}
    for h in ("A", "B"):
        mask = X[cfg.data.id_col].isin(halves.loc[halves.half == h, "id"]).to_numpy()
        out[h] = (X[mask].reset_index(drop=True), y[mask].reset_index(drop=True))
    return out


def main() -> dict:
    """Compare calibrators on VAL-B, keep the best, save reliability diagrams and metrics."""
    cfg = get_config()
    setup_mlflow(cfg)
    pipe = joblib.load(cfg.paths.artifacts / "tuned_full_pipeline.joblib")
    X_val, y_val = load_xy("val", cfg)
    halves = split_val_halves(X_val[cfg.data.id_col], y_val, cfg.random_state)
    halves.to_parquet(cfg.paths.processed / HALVES_FILE, index=False)
    parts = load_val_halves(cfg)
    (X_a, y_a), (X_b, y_b) = parts["A"], parts["B"]

    pipes, probs, candidates = {}, {}, {}
    for method in cfg.train.calibration_methods:
        pipes[method] = calibrate_pipeline(pipe, X_a, y_a, method)
        probs[method] = pipes[method].predict_proba(X_b)[:, 1]
        candidates[method] = compute_metrics(y_b, probs[method])
    chosen = pick_method(candidates)
    before = compute_metrics(y_b, pipe.predict_proba(X_b)[:, 1])
    after = candidates[chosen]
    result = {
        "selected": chosen,
        "selection_rule": "lowest Brier score on VAL half B",
        "fit_on": "VAL half A",
        "assessed_on": "VAL half B",
        "n_half_a": len(y_a),
        "n_half_b": len(y_b),
        "candidates": candidates,
        "before": before,
        "after": after,
        "brier_reduction_pct": 100 * (before["brier"] - after["brier"]) / before["brier"],
    }
    write_json(result, cfg.paths.metrics / CALIBRATION_FILE)
    labels = {NO_CALIBRATION: "uncalibrated"}
    fig = plots.reliability_figure(
        {labels.get(m, f"{m} (fit on VAL-A)"): (y_b, probs[m]) for m in probs},
        cfg.paths.figures / "reliability_before_after.png",
        f"Reliability on VAL half B (10 quantile bins); kept: {chosen}",
    )
    joblib.dump(pipes[chosen], cfg.paths.artifacts / "calibrated_full_pipeline.joblib")
    with mlflow.start_run(run_name="calibration"):
        mlflow.set_tags({"stage": "calibration", "selected_method": chosen})
        for method, m in candidates.items():
            mlflow.log_metrics({f"{method}_{k}": v for k, v in m.items()})
        mlflow.log_artifact(str(fig))
    for method, m in candidates.items():
        logger.info(
            "%-9s Brier %.5f  log loss %.4f  PR-AUC %.4f  mean PD %.4f (observed %.4f)",
            method,
            m["brier"],
            m["log_loss"],
            m["pr_auc"],
            m["mean_pd"],
            m["positive_rate"],
        )
    logger.info("Selected calibration: %s", chosen)
    return result


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    main()
