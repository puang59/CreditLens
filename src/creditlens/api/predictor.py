"""Loads the serving pipeline + metadata once and scores applications (single or batch)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from creditlens.models.common import underlying_model
from creditlens.models.explain import reason_codes
from creditlens.models.threshold import decide_many

logger = logging.getLogger(__name__)


class Predictor:
    """Wraps model.joblib (engineering -> preprocessing -> calibrated LightGBM) and metadata."""

    def __init__(self, model_dir: str | Path, top_k: int = 3) -> None:
        model_dir = Path(model_dir)
        self.pipeline = joblib.load(model_dir / "model.joblib")
        self.metadata: dict = json.loads((model_dir / "metadata.json").read_text())
        self.top_k = top_k
        self.schema = {f["name"]: f for f in self.metadata["input_schema"]}
        self.columns = list(self.schema)
        self.cat_cols = list(self.metadata["categorical_features"])
        self.num_cols = [c for c in self.columns if c not in self.cat_cols]
        self.allowed = {c: set(self.schema[c].get("categories", [])) for c in self.cat_cols}
        self.preprocess = self.pipeline[:-1]
        self.calibrated = self.pipeline[-1]
        self.booster = underlying_model(self.pipeline).booster_
        self.feature_names = list(self.pipeline.named_steps["preprocess"].get_feature_names_out())
        self.band = tuple(self.metadata["band"])
        self.threshold = float(self.metadata["threshold"])
        self.model_version = self.metadata["model_version"]
        logger.info("Loaded %s with %d input fields", self.model_version, len(self.columns))

    def to_frame(self, records: list[dict]) -> pd.DataFrame:
        """Records -> DataFrame in training column order; absent optional fields become NaN."""
        # Built column-block-wise with numpy: much faster than per-column pandas casts for the
        # 1-row frames the API sees (None -> NaN in both blocks, as in training).
        num = np.array([[r.get(c) for c in self.num_cols] for r in records], dtype="float64")
        cat = np.array(
            [[np.nan if r.get(c) is None else r[c] for c in self.cat_cols] for r in records],
            dtype=object,
        )
        df = pd.concat(
            [
                pd.DataFrame(num.reshape(len(records), -1), columns=self.num_cols),
                pd.DataFrame(cat.reshape(len(records), -1), columns=self.cat_cols),
            ],
            axis=1,
        )
        return df[self.columns]

    def unknown_categories(self, records: list[dict]) -> dict[str, list[str]]:
        """Categorical values never seen in training (allowed, but worth a warning)."""
        unknown: dict[str, set] = {}
        for rec in records:
            for col in self.cat_cols:
                val = rec.get(col)
                if val is not None and val not in self.allowed[col]:
                    unknown.setdefault(col, set()).add(str(val))
        return {k: sorted(v) for k, v in unknown.items()}

    def predict_batch(self, records: list[dict]) -> list[dict]:
        """Vectorised scoring: PD, decision and top reason codes for every record."""
        unknown = self.unknown_categories(records)
        if unknown:
            logger.warning("unseen categories (mapped to 'infrequent'): %s", unknown)
        df = self.to_frame(records)
        Xt = self.preprocess.transform(df)
        pds = self.calibrated.predict_proba(Xt)[:, 1]
        contrib = np.asarray(self.booster.predict(np.asarray(Xt), pred_contrib=True))[:, :-1]
        decisions = decide_many(pds, self.band)
        raw = df.to_dict(orient="records")
        return [
            {
                "probability_of_default": float(p),
                "decision": str(d),
                "reasons": reason_codes(c, self.feature_names, self.top_k, self.cat_cols, r),
            }
            for p, d, c, r in zip(pds, decisions, contrib, raw, strict=True)
        ]

    def predict_one(self, record: dict) -> dict:
        """Score a single application."""
        return self.predict_batch([record])[0]

    def info(self) -> dict:
        """Model card summary for /model-info."""
        m = self.metadata
        return {
            "model_version": self.model_version,
            "trained_at": m.get("trained_at"),
            "git_sha": m.get("git_sha"),
            "threshold": self.threshold,
            "band": list(self.band),
            "costs": m.get("costs"),
            "test_metrics": m.get("test_metrics"),
            "serving_tradeoff": m.get("serving_tradeoff"),
            "input_fields": m["input_schema"],
        }
