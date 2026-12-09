"""The request schema must match the serving model's inputs (metadata.json is in git)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from creditlens.api.schemas import EXAMPLE_APPLICATION, BatchRequest, LoanApplication

ROOT = Path(__file__).resolve().parents[1]
METADATA = ROOT / "artifacts" / "metadata.json"


@pytest.fixture(scope="module")
def schema() -> list[dict]:
    if not METADATA.exists():
        pytest.skip("artifacts/metadata.json not found")
    return json.loads(METADATA.read_text())["input_schema"]


def test_fields_match_model_inputs(schema):
    assert set(LoanApplication.model_fields) == {f["name"] for f in schema}


def test_required_fields_are_the_never_missing_ones(schema):
    required = {n for n, f in LoanApplication.model_fields.items() if f.is_required()}
    assert required == {f["name"] for f in schema if not f["nullable"]}


def test_closed_category_sets_cover_training_values(schema):
    by_name = {f["name"]: f for f in schema}
    for name in ("FLAG_OWN_CAR", "WEEKDAY_APPR_PROCESS_START"):
        for value in by_name[name]["categories"]:
            LoanApplication(**{**EXAMPLE_APPLICATION, name: value})


def test_example_matches_docs():
    path = ROOT / "docs" / "example_request.json"
    if not path.exists():
        pytest.skip("docs/example_request.json not found")
    assert json.loads(path.read_text()) == EXAMPLE_APPLICATION


@pytest.mark.parametrize("value", [-500, 0, 365243])
def test_days_employed_accepts_negative_or_not_employed_code(value):
    LoanApplication(**{**EXAMPLE_APPLICATION, "DAYS_EMPLOYED": value})


def test_days_employed_rejects_other_positive_values():
    with pytest.raises(ValidationError, match="DAYS_EMPLOYED"):
        LoanApplication(**{**EXAMPLE_APPLICATION, "DAYS_EMPLOYED": 100})


def test_batch_must_not_be_empty():
    with pytest.raises(ValidationError):
        BatchRequest(applications=[])
