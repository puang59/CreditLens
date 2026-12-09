"""QUALITY GATE: the exported serving model must clear the minimum ROC-AUC on the holdout."""

from __future__ import annotations

from sklearn.metrics import roc_auc_score

from creditlens.config import get_config


def test_serving_model_auc_gate(predictor, holdout):
    gate = get_config().train.quality_gate_min_auc
    X = holdout.drop(columns="TARGET")
    pds = predictor.pipeline.predict_proba(predictor.to_frame(X.to_dict("records")))[:, 1]
    auc = roc_auc_score(holdout["TARGET"], pds)
    assert auc >= gate, f"quality gate failed: AUC {auc:.4f} < {gate}"


def test_calibration_sanity(predictor, holdout):
    X = holdout.drop(columns="TARGET")
    pds = predictor.pipeline.predict_proba(predictor.to_frame(X.to_dict("records")))[:, 1]
    # calibrated PDs should average close to the observed default rate (~8%)
    assert abs(pds.mean() - holdout["TARGET"].mean()) < 0.01
