"""Locust load test: POST /predict with randomised but valid applications.

Run headless (what `reports/metrics/latency.json` was produced with):
    locust -f load_tests/locustfile.py --headless -u 20 -r 5 -t 60s --host http://localhost:8080 \
        --csv reports/metrics/locust
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from locust import HttpUser, between, events, task

ROOT = Path(__file__).resolve().parents[1]
LATENCY_FILE = ROOT / "reports" / "metrics" / "latency.json"
DAYS_EMPLOYED_NOT_EMPLOYED = 365243
SCHEMA = json.loads((ROOT / "artifacts" / "metadata.json").read_text())["input_schema"]
rng = random.Random(42)


def random_application() -> dict:
    """Sample each field within its training p01-p99 range (categoricals uniformly)."""
    app = {}
    for f in SCHEMA:
        if f["type"] == "category":
            app[f["name"]] = rng.choice(f["categories"])
            continue
        if f.get("nullable") and rng.random() < f.get("missing_rate", 0):
            continue
        lo, hi = f["p01"], f["p99"]
        value = rng.uniform(lo, hi)
        if f["name"].startswith("AMT_"):
            value = max(value, 1.0)
        if f["name"].startswith("EXT_SOURCE"):
            value = min(max(value, 0.0), 1.0)
        if f["name"] == "DAYS_EMPLOYED" and value > 0:
            value = DAYS_EMPLOYED_NOT_EMPLOYED  # the only valid positive value
        app[f["name"]] = int(round(value)) if f["type"] == "integer" else value
    return app


class Applicant(HttpUser):
    """One simulated client scoring applications back to back."""

    wait_time = between(0.05, 0.2)

    @task
    def predict(self) -> None:
        """Score one random application."""
        with self.client.post("/predict", json=random_application(), catch_response=True) as r:
            if r.status_code != 200:
                r.failure(f"{r.status_code}: {r.text[:200]}")


@events.quitting.add_listener
def write_latency_summary(environment, **_kwargs) -> None:
    """Save end-to-end latency percentiles (ms) and throughput for the README."""
    total = environment.stats.total
    if not total.num_requests:
        return
    summary = {
        "endpoint": "POST /predict",
        "users": environment.runner.target_user_count if environment.runner else None,
        "requests": total.num_requests,
        "failures": total.num_failures,
        "rps": round(total.total_rps, 1),
        "p50_ms": total.get_response_time_percentile(0.50),
        "p95_ms": total.get_response_time_percentile(0.95),
        "p99_ms": total.get_response_time_percentile(0.99),
        "mean_ms": round(total.avg_response_time, 1),
        "max_ms": round(total.max_response_time, 1),
    }
    LATENCY_FILE.write_text(json.dumps(summary, indent=2) + "\n")
