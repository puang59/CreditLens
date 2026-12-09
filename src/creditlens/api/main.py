"""FastAPI service: /health, /model-info, /predict and /predict/batch."""

from __future__ import annotations

import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic_settings import BaseSettings, SettingsConfigDict

from creditlens.api.logging_utils import PredictionLog, configure_json_logging
from creditlens.api.predictor import Predictor
from creditlens.api.schemas import (
    BatchRequest,
    BatchResponse,
    LoanApplication,
    ModelInfo,
    PredictionResponse,
)

logger = logging.getLogger("creditlens.api")


class Settings(BaseSettings):
    """Runtime configuration from environment variables."""

    model_config = SettingsConfigDict(env_file=None, protected_namespaces=())

    model_dir: str = "artifacts"
    log_level: str = "INFO"
    prediction_log_path: str | None = "logs/predictions.jsonl"
    cors_origins: str = "http://localhost:8501"
    port: int = 8080


settings = Settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once at startup."""
    configure_json_logging(settings.log_level)
    app.state.predictor = Predictor(settings.model_dir)
    app.state.prediction_log = PredictionLog(settings.prediction_log_path)
    logger.info("startup complete", extra={"model_version": app.state.predictor.model_version})
    yield


app = FastAPI(
    title="CreditLens API",
    description="Calibrated probability of default, a cost-based decision and SHAP reason codes.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
    expose_headers=["X-Request-ID"],
)


@app.middleware("http")
async def request_context(request: Request, call_next):
    """Attach a request ID, time the request and emit one structured log line."""
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    response = await call_next(request)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Latency-Ms"] = str(latency_ms)
    extra = {
        "request_id": request_id,
        "endpoint": request.url.path,
        "status": response.status_code,
        "latency_ms": latency_ms,
    }
    extra.update(getattr(request.state, "log_extra", {}))
    logger.info("request", extra=extra)
    return response


@app.get("/health")
def health() -> dict:
    """Liveness probe; does not touch the model."""
    return {"status": "ok"}


@app.get("/model-info", response_model=ModelInfo)
def model_info(request: Request) -> dict:
    """Model version, metrics, threshold, band and input fields."""
    return request.app.state.predictor.info()


def _score(request: Request, applications: list[LoanApplication]) -> list[dict]:
    """Score validated applications and write the prediction log."""
    predictor: Predictor = request.app.state.predictor
    records = [a.model_dump() for a in applications]
    results = predictor.predict_batch(records)
    request.app.state.prediction_log.append(records, results, predictor.model_version)
    return results


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication, request: Request) -> dict:
    """Score one application."""
    result = _score(request, [application])[0]
    version = request.app.state.predictor.model_version
    request.state.log_extra = {
        "pd": round(result["probability_of_default"], 5),
        "decision": result["decision"],
        "model_version": version,
    }
    return {"request_id": request.state.request_id, "model_version": version, **result}


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(batch: BatchRequest, request: Request) -> dict:
    """Score up to 1000 applications in one vectorised call."""
    results = _score(request, batch.applications)
    version = request.app.state.predictor.model_version
    request.state.log_extra = {"n": len(results), "model_version": version}
    rid = request.state.request_id
    return {
        "request_id": rid,
        "model_version": version,
        "predictions": [
            {"request_id": f"{rid}-{i}", "model_version": version, **r}
            for i, r in enumerate(results)
        ],
    }
