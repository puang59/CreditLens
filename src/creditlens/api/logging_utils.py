"""Structured JSON request logs (no applicant data) and the drift prediction log."""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

ALLOWED_LOG_FIELDS = (
    "request_id",
    "endpoint",
    "status",
    "latency_ms",
    "pd",
    "decision",
    "model_version",
    "n",
)


class JsonFormatter(logging.Formatter):
    """Render records as one JSON object per line with whitelisted extra fields only."""

    def format(self, record: logging.LogRecord) -> str:
        """Format a log record as JSON."""
        payload = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in ALLOWED_LOG_FIELDS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        return json.dumps(payload)


def configure_json_logging(level: str = "INFO") -> None:
    """Install the JSON formatter on the root logger."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())


class PredictionLog:
    """Append-only JSONL log of serving inputs + PD + decision, used as the drift 'current' data.

    This project uses synthetic/demo traffic. In production this would go to a governed,
    access-controlled store, because it contains applicant attributes.
    """

    def __init__(self, path: str | Path | None) -> None:
        self.path = Path(path) if path else None
        self._lock = threading.Lock()
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def append(self, features: list[dict], results: list[dict], model_version: str) -> None:
        """Append one line per scored application."""
        if not self.path:
            return
        ts = datetime.now(UTC).isoformat(timespec="seconds")
        lines = [
            json.dumps(
                {
                    "ts": ts,
                    "model_version": model_version,
                    "features": f,
                    "pd": r["probability_of_default"],
                    "decision": r["decision"],
                },
                default=str,
            )
            for f, r in zip(features, results, strict=True)
        ]
        with self._lock, self.path.open("a") as fh:
            fh.write("\n".join(lines) + "\n")
