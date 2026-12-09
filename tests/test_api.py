"""API contract tests against the real exported model."""

from __future__ import annotations

import json

import pytest


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
    assert r.headers["X-Request-ID"]


def test_model_info(client):
    info = client.get("/model-info").json()
    assert info["model_version"]
    low, high = info["band"]
    assert 0 <= low <= info["threshold"] <= high <= 1
    assert info["input_fields"]


def test_predict_valid(client, payload):
    r = client.post("/predict", json=payload)
    assert r.status_code == 200, r.text
    body = r.json()
    assert set(body) == {
        "request_id",
        "probability_of_default",
        "decision",
        "reasons",
        "model_version",
    }
    assert 0.0 <= body["probability_of_default"] <= 1.0
    assert body["decision"] in {"APPROVE", "REVIEW", "REJECT"}
    assert 1 <= len(body["reasons"]) <= 3
    assert all(r["impact"] > 0 and "__" not in r["feature"] for r in body["reasons"])
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_request_id_is_propagated(client, payload):
    r = client.post("/predict", json=payload, headers={"X-Request-ID": "abc-123"})
    assert r.json()["request_id"] == "abc-123"


@pytest.mark.parametrize(
    "field, value",
    [("AMT_INCOME_TOTAL", -1000.0), ("EXT_SOURCE_2", 1.5), ("AMT_CREDIT", 0), ("DAYS_BIRTH", 100)],
)
def test_predict_invalid_returns_422(client, payload, field, value):
    r = client.post("/predict", json={**payload, field: value})
    assert r.status_code == 422
    assert field in json.dumps(r.json()["detail"])


def test_unknown_field_rejected(client, payload):
    assert client.post("/predict", json={**payload, "SSN": "123"}).status_code == 422


def test_missing_optional_fields_ok(client, payload, predictor):
    required = {f["name"] for f in predictor.metadata["input_schema"] if not f["nullable"]}
    minimal = {k: v for k, v in payload.items() if k in required}
    r = client.post("/predict", json=minimal)
    assert r.status_code == 200, r.text


def test_unseen_category_is_accepted(client, payload, predictor):
    if not predictor.cat_cols:
        pytest.skip("serving model has no categorical inputs")
    col = predictor.cat_cols[0]
    r = client.post("/predict", json={**payload, col: "Never seen before"})
    assert r.status_code == 200


def test_batch_of_three(client, payload):
    r = client.post("/predict/batch", json={"applications": [payload] * 3})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 3
    assert len({p["probability_of_default"] for p in preds}) == 1


def test_batch_limit(client, payload):
    r = client.post("/predict/batch", json={"applications": [payload] * 1001})
    assert r.status_code == 422


def test_prediction_log_has_no_request_metadata_leak(client, payload):
    client.post("/predict", json=payload)
    lines = client.prediction_log_path.read_text().strip().splitlines()
    rec = json.loads(lines[-1])
    assert {"ts", "model_version", "features", "pd", "decision"} == set(rec)


def test_predictor_batch_matches_single(predictor, payload):
    single = predictor.predict_one(payload)
    batch = predictor.predict_batch([payload, payload])
    assert batch[0] == single == batch[1]
