"""Shared pytest fixtures."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXAMPLE = ROOT / "docs" / "example_request.json"
NEEDS_MODEL = "artifacts/model.joblib not found: run `make export` (or download the model release)"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def _have_model() -> bool:
    return (ARTIFACTS / "model.joblib").exists() and (ARTIFACTS / "metadata.json").exists()


@pytest.fixture
def tiny_df() -> pd.DataFrame:
    """Small synthetic application frame."""
    rng = np.random.default_rng(0)
    n = 50
    return pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": rng.uniform(5e4, 3e5, n),
            "AMT_CREDIT": rng.uniform(1e5, 1e6, n),
            "AMT_ANNUITY": rng.uniform(5e3, 5e4, n),
            "DAYS_BIRTH": -rng.integers(8000, 24000, n),
            "EXT_SOURCE_2": rng.random(n),
            "NAME_INCOME_TYPE": rng.choice(["Working", "Pensioner"], n),
        }
    )


@pytest.fixture(scope="session")
def predictor():
    """The exported serving Predictor (skipped when artifacts are missing)."""
    if not _have_model():
        pytest.skip(NEEDS_MODEL)
    from creditlens.api.predictor import Predictor

    return Predictor(ARTIFACTS)


@pytest.fixture(scope="session")
def client(tmp_path_factory):
    """FastAPI TestClient with the real model loaded via the lifespan."""
    if not _have_model():
        pytest.skip(NEEDS_MODEL)
    log_path = tmp_path_factory.mktemp("logs") / "predictions.jsonl"
    os.environ["MODEL_DIR"] = str(ARTIFACTS)
    os.environ["PREDICTION_LOG_PATH"] = str(log_path)
    from fastapi.testclient import TestClient

    import creditlens.api.main as main

    main.settings = main.Settings()
    with TestClient(main.app) as c:
        c.prediction_log_path = log_path
        yield c


@pytest.fixture
def payload() -> dict:
    """A valid example application (the one documented in the README / OpenAPI example)."""
    if not EXAMPLE.exists():
        pytest.skip(NEEDS_MODEL)
    return json.loads(EXAMPLE.read_text())


@pytest.fixture(scope="session")
def holdout() -> pd.DataFrame:
    """The stratified TEST holdout shipped with the model for the quality gate."""
    path = ARTIFACTS / "quality_holdout.parquet"
    if not path.exists() or not _have_model():
        pytest.skip(NEEDS_MODEL)
    return pd.read_parquet(path)


@pytest.fixture
def tmp_project(tmp_path, monkeypatch) -> Path:
    """A throwaway project root (real configs + SQL) so tests never touch the repo's outputs."""
    import creditlens.config as config

    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    shutil.copytree(ROOT / "sql", tmp_path / "sql")
    monkeypatch.setattr(config, "PROJECT_ROOT", tmp_path)
    config.get_config.cache_clear()
    yield tmp_path
    config.get_config.cache_clear()
