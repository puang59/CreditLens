"""Build the reduced-input serving model and export everything the API needs to artifacts/.

The full model relies on bureau / previous-application / installment aggregates that an API
caller cannot send. The serving model uses only application-form fields (the top-N raw inputs by
mean |SHAP|), is retrained with the tuned config, calibrated and thresholded the same way.

Explainer choice: no explainer.joblib is exported. The API computes TreeSHAP values with
LightGBM's native ``pred_contrib=True`` on the booster inside model.joblib; this is exact,
needs no extra file and keeps the heavy ``shap`` dependency out of the serving image.
"""

from __future__ import annotations

import logging
import subprocess
from datetime import UTC, datetime

import numpy as np
import pandas as pd

from creditlens.features.engineering import ENGINEERED_INPUTS
from creditlens.models.common import is_sql_feature

logger = logging.getLogger(__name__)

REFERENCE_ROWS = 5000
HOLDOUT_ROWS = 5000


def select_serving_columns(
    importance: pd.Series, n: int, available: list[str], exclude: list[str] | None = None
) -> list[str]:
    """Top-n raw application columns by importance, expanding engineered features to their inputs."""
    exclude_set = set(exclude or [])
    available_set = set(available)
    chosen: list[str] = []
    for feature in importance.sort_values(ascending=False).index:
        if is_sql_feature(feature):
            continue
        inputs = ENGINEERED_INPUTS.get(feature, [feature])
        new = [c for c in inputs if c in available_set and c not in exclude_set and c not in chosen]
        if not new or len(chosen) + len(new) > n:
            continue
        chosen.extend(new)
        if len(chosen) == n:
            break
    return chosen


def input_schema(X: pd.DataFrame, cat_cols: list[str]) -> list[dict]:
    """Field names, types, allowed categories and typical ranges for the API and UI."""
    from creditlens.features.preprocessing import is_categorical

    schema = []
    for col in X.columns:
        s = X[col]
        entry: dict = {"name": col, "nullable": bool(s.isna().any())}
        if col in cat_cols or is_categorical(s):
            entry["type"] = "category"
            counts = s.dropna().astype(str).value_counts()
            entry["categories"] = counts.index.tolist()
        else:
            v = pd.to_numeric(s, errors="coerce")
            is_int = bool(np.all(np.mod(v.dropna(), 1) == 0))
            entry.update(
                {
                    "type": "integer" if is_int else "number",
                    "min": float(v.min()),
                    "max": float(v.max()),
                    "p01": float(v.quantile(0.01)),
                    "median": float(v.median()),
                    "p99": float(v.quantile(0.99)),
                    "missing_rate": float(v.isna().mean()),
                }
            )
        schema.append(entry)
    return schema


def example_request(schema: list[dict]) -> dict:
    """A synthetic 'typical applicant': medians, the top category, null where most rows are null."""
    example: dict = {}
    for field in schema:
        if field.get("missing_rate", 0.0) > 0.5:
            example[field["name"]] = None
        elif field["type"] == "category":
            example[field["name"]] = field["categories"][0]
        elif field["type"] == "integer":
            example[field["name"]] = int(round(field["median"]))
        else:
            example[field["name"]] = round(float(field["median"]), 4)
    return example


def monotonicity_check(pipe, X: pd.DataFrame, y: pd.Series) -> dict:
    """AUC/Brier plus how often PD rises when income doubles or EXT_SOURCE_2 improves."""
    from creditlens.models.metrics import compute_metrics

    p = pipe.predict_proba(X)[:, 1]
    m = compute_metrics(y, p)
    out = {"roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "brier": m["brier"]}
    if "AMT_INCOME_TOTAL" in X:
        q = pipe.predict_proba(X.assign(AMT_INCOME_TOTAL=X["AMT_INCOME_TOTAL"] * 2))[:, 1]
        out["income_x2_share_pd_up"] = float(np.mean(q > p + 1e-12))
    if "EXT_SOURCE_2" in X:
        bumped = X.assign(EXT_SOURCE_2=(X["EXT_SOURCE_2"] + 0.2).clip(upper=1.0))
        q = pipe.predict_proba(bumped)[:, 1]
        out["ext_source_2_plus_0.2_share_pd_up"] = float(np.mean(q > p + 1e-12))
    return out


def git_sha() -> str:
    """Current git commit, or 'unknown' outside a repository."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # pragma: no cover
        return "unknown"


def main() -> dict:  # pragma: no cover - orchestration (trains, scores TEST, writes artifacts)
    """Train the serving model, record the trade-off vs the full model and export artifacts."""
    import joblib
    import mlflow
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import train_test_split

    from creditlens.config import get_config
    from creditlens.data.samples import (
        HOLDOUT_FILE,
        REFERENCE_FILE,
        SAMPLE_IDS_FILE,
        save_sample_ids,
    )
    from creditlens.features.preprocessing import build_full_pipeline, infer_columns
    from creditlens.models.calibrate import (
        calibrate_pipeline,
        load_val_halves,
        selected_method,
    )
    from creditlens.models.common import (
        best_iteration,
        fit_with_early_stopping,
        load_xy,
        read_json,
        setup_mlflow,
        write_json,
    )
    from creditlens.models.metrics import DEFAULT_CI_METRICS, bootstrap_ci, compute_metrics
    from creditlens.models.threshold import select_threshold
    from creditlens.models.tune import MAX_ROUNDS, to_sklearn_params

    cfg = get_config()
    art, rs = cfg.paths.artifacts, cfg.random_state
    setup_mlflow(cfg)

    importance = pd.read_csv(cfg.paths.metrics / "shap_importance_raw.csv", index_col=0).iloc[:, 0]
    X_tr, y_tr = load_xy("train", cfg)
    application_cols = [
        c
        for c in X_tr.columns
        if not is_sql_feature(c) and c not in (cfg.data.id_col, *cfg.train.drop_cols)
    ]
    cols = select_serving_columns(
        importance, cfg.train.n_api_features, application_cols, cfg.train.serving_exclude_cols
    )
    logger.info("Serving inputs (%d): %s", len(cols), cols)

    X_val, y_val = load_xy("val", cfg)
    halves = load_val_halves(cfg)
    (X_a, y_a), (X_b, y_b) = halves["A"], halves["B"]
    num, cat = infer_columns(X_tr[cols])
    best = read_json(art / "best_params.json")["params"]
    monotone = cfg.train.serving_monotone_constraints

    def train(constraints: dict[str, int] | None):
        model = LGBMClassifier(
            n_estimators=MAX_ROUNDS,
            random_state=rs,
            n_jobs=-1,
            verbose=-1,
            **to_sklearn_params(best),
        )
        pipe = build_full_pipeline(model, num, cat, scale=False)
        return fit_with_early_stopping(
            pipe,
            X_tr[cols],
            y_tr,
            X_val[cols],
            y_val,
            cfg.train.early_stopping_rounds,
            monotone=constraints,
            monotone_method=cfg.train.monotone_constraints_method,
        )

    pipe = train(monotone or None)
    # Ablation on VAL half B only: what do the monotone constraints cost, and what do they fix?
    ablation = {"served": monotonicity_check(pipe, X_b[cols], y_b), "constraints": monotone}
    if monotone:
        ablation["unconstrained"] = monotonicity_check(train(None), X_b[cols], y_b)
    write_json(ablation, cfg.paths.metrics / "monotone_ablation.json")
    logger.info("Monotone ablation on VAL-B: %s", ablation)
    serving = calibrate_pipeline(pipe, X_a[cols], y_a, selected_method(cfg))

    biz = cfg.business
    p_b = serving.predict_proba(X_b[cols])[:, 1]
    thr_res = select_threshold(
        y_b,
        p_b,
        biz.cost_false_negative,
        biz.cost_false_positive,
        biz.review_band_width,
        biz.cost_ratios_for_sensitivity,
    )
    threshold = {k: thr_res[k] for k in ("t_star", "band_low", "band_high", "c_fn", "c_fp")}

    X_te, y_te = load_xy("test", cfg)
    p_test = serving.predict_proba(X_te[cols])[:, 1]
    serving_metrics = compute_metrics(y_te, p_test)
    serving_ci = bootstrap_ci(y_te, p_test, DEFAULT_CI_METRICS, n_boot=1000, seed=rs)
    full = read_json(cfg.paths.metrics / "test_metrics.json")
    tradeoff = {
        "n_serving_features": len(cols),
        "serving_features": cols,
        "full_model": {
            k: full["metrics_calibrated"][k] for k in ("roc_auc", "pr_auc", "ks", "brier")
        },
        "serving_model": {k: serving_metrics[k] for k in ("roc_auc", "pr_auc", "ks", "brier")},
        "serving_ci_95": serving_ci,
        "auc_drop": full["metrics_calibrated"]["roc_auc"] - serving_metrics["roc_auc"],
        "serving_threshold": threshold,
        "serving_best_iteration": best_iteration(pipe[-1]),
        "monotone_constraints": monotone,
    }
    write_json(tradeoff, cfg.paths.metrics / "serving_tradeoff.json")

    # Register the serving model in MLflow and export artifacts
    name = cfg.train.mlflow.serving_model_name
    with mlflow.start_run(run_name="serving_model"):
        mlflow.set_tags({"feature_set": "serving", "stage": "export"})
        mlflow.log_params({"n_features": len(cols), **threshold})
        mlflow.log_metrics({f"test_{k}": v for k, v in serving_metrics.items()})
        info = mlflow.sklearn.log_model(
            serving, name="model", registered_model_name=name, serialization_format="cloudpickle"
        )
    version = f"{name}:{info.registered_model_version}"

    joblib.dump(serving, art / "model.joblib", compress=3)
    reference = X_tr.sample(n=REFERENCE_ROWS, random_state=rs)
    reference[cols].reset_index(drop=True).to_parquet(art / REFERENCE_FILE, index=False)
    hold_idx, _ = train_test_split(
        np.arange(len(y_te)), train_size=HOLDOUT_ROWS, stratify=y_te, random_state=rs
    )
    holdout = X_te.iloc[hold_idx]
    holdout[cols].assign(TARGET=y_te.iloc[hold_idx].to_numpy()).reset_index(drop=True).to_parquet(
        art / HOLDOUT_FILE, index=False
    )
    # Only the IDs go into git; the rows are rebuilt from Kaggle (creditlens.data.samples)
    save_sample_ids(reference[cfg.data.id_col], holdout[cfg.data.id_col], art / SAMPLE_IDS_FILE)

    metadata = {
        "model_version": version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "input_schema": input_schema(X_tr[cols], cat),
        "numeric_features": [c for c in cols if c not in cat],
        "categorical_features": cat,
        "threshold": threshold["t_star"],
        "band": [threshold["band_low"], threshold["band_high"]],
        "costs": {"c_fn": threshold["c_fn"], "c_fp": threshold["c_fp"]},
        "test_metrics": {**serving_metrics, "ci_95": serving_ci},
        "serving_tradeoff": {
            "full_model_auc": tradeoff["full_model"]["roc_auc"],
            "serving_model_auc": tradeoff["serving_model"]["roc_auc"],
            "auc_drop": tradeoff["auc_drop"],
        },
        "monotone_constraints": monotone,
        "explainer": "lightgbm pred_contrib (TreeSHAP, log-odds of the uncalibrated booster)",
    }
    write_json(metadata, art / "metadata.json")
    write_json(
        example_request(metadata["input_schema"]), cfg.root / "docs" / "example_request.json"
    )
    logger.info(
        "Exported %s: TEST AUC %.4f (full %.4f), t*=%.2f",
        version,
        serving_metrics["roc_auc"],
        tradeoff["full_model"]["roc_auc"],
        threshold["t_star"],
    )
    return metadata


if __name__ == "__main__":  # pragma: no cover
    from creditlens.config import setup_logging

    setup_logging()
    main()
