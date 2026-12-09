"""Evaluation samples that ship with the model, without redistributing Kaggle data.

The quality gate needs a labelled TEST holdout and drift monitoring needs a TRAIN reference
sample. Kaggle's competition rules do not allow republishing the data, so only the row IDs are
committed (artifacts/sample_ids.csv). Anyone with Kaggle access (CI uses a repository secret)
rebuilds the exact same parquet files from application_train.csv with:

    python -m creditlens.data.samples [--csv data/raw/application_train.csv]
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import pandas as pd

from creditlens.config import get_config, setup_logging
from creditlens.data.ingest import downcast

logger = logging.getLogger(__name__)

SAMPLE_IDS_FILE = "sample_ids.csv"
REFERENCE_FILE = "reference_sample.parquet"
HOLDOUT_FILE = "quality_holdout.parquet"


def save_sample_ids(reference_ids: pd.Series, holdout_ids: pd.Series, path: Path) -> None:
    """Write the ordered row IDs of both samples (the only part that goes into git)."""
    pd.concat(
        [
            pd.DataFrame({"SK_ID_CURR": reference_ids.to_numpy(), "sample": "reference"}),
            pd.DataFrame({"SK_ID_CURR": holdout_ids.to_numpy(), "sample": "holdout"}),
        ]
    ).to_csv(path, index=False)


def rebuild_samples(
    application: pd.DataFrame, ids: pd.DataFrame, cols: list[str], id_col: str, target: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reference, holdout) frames in the committed ID order, typed exactly as at export."""
    table = downcast(application).set_index(id_col)
    missing = set(ids[id_col]) - set(table.index)
    if missing:
        raise ValueError(f"{len(missing)} sample IDs are not in application_train")

    def rows(name: str) -> pd.DataFrame:
        wanted = ids.loc[ids["sample"] == name, id_col]
        return table.loc[wanted.to_numpy()].reset_index(drop=True)

    reference = rows("reference")[cols]
    holdout = rows("holdout")
    holdout = holdout[cols].assign(**{target: holdout[target].astype(int).to_numpy()})
    return reference, holdout


def main(csv: Path | None = None) -> None:  # pragma: no cover - needs the Kaggle CSV
    """Rebuild artifacts/reference_sample.parquet and quality_holdout.parquet from Kaggle data."""
    cfg = get_config()
    art = cfg.paths.artifacts
    csv = csv or cfg.paths.raw / "application_train.csv"
    meta = json.loads((art / "metadata.json").read_text())
    cols = [f["name"] for f in meta["input_schema"]]
    ids = pd.read_csv(art / SAMPLE_IDS_FILE)
    usecols = [cfg.data.id_col, cfg.data.target, *cols]
    application = pd.read_csv(csv, usecols=usecols)
    reference, holdout = rebuild_samples(application, ids, cols, cfg.data.id_col, cfg.data.target)
    reference.to_parquet(art / REFERENCE_FILE, index=False)
    holdout.to_parquet(art / HOLDOUT_FILE, index=False)
    logger.info(
        "Rebuilt %d reference and %d holdout rows from %s", len(reference), len(holdout), csv
    )


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=None, help="path to application_train.csv")
    main(parser.parse_args().csv)
