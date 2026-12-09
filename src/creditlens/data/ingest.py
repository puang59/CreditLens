"""Read the raw Kaggle CSVs, downcast numeric types and write interim parquet files."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from creditlens.config import get_config, setup_logging

logger = logging.getLogger(__name__)


def memory_mb(df: pd.DataFrame) -> float:
    """Return the deep memory footprint of a DataFrame in MB."""
    return float(df.memory_usage(deep=True).sum() / 1024**2)


def downcast(df: pd.DataFrame) -> pd.DataFrame:
    """Downcast float64 to float32 and ints to the smallest safe integer type."""
    out = df.copy()
    for col in out.columns:
        dtype = out[col].dtype
        if pd.api.types.is_float_dtype(dtype) and dtype == np.float64:
            out[col] = out[col].astype(np.float32)
        elif pd.api.types.is_integer_dtype(dtype):
            out[col] = pd.to_numeric(out[col], downcast="integer")
    return out


def ingest_table(name: str, raw_dir: Path, interim_dir: Path) -> pd.DataFrame:
    """Load one raw CSV, downcast it and save it as parquet."""
    src = raw_dir / f"{name}.csv"
    if not src.exists():
        raise FileNotFoundError(f"{src} not found. Run `make download` first.")
    df = pd.read_csv(src)
    before = memory_mb(df)
    df = downcast(df)
    after = memory_mb(df)
    saved = 100 * (before - after) / before if before else 0.0
    logger.info(
        "%-24s rows=%9d cols=%4d  mem %8.1f MB -> %8.1f MB (%.1f%% saved)",
        name,
        len(df),
        df.shape[1],
        before,
        after,
        saved,
    )
    interim_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(interim_dir / f"{name}.parquet", index=False)
    return df


def main() -> None:
    """Ingest every configured table."""
    cfg = get_config()
    for name in cfg.data.tables:
        ingest_table(name, cfg.paths.raw, cfg.paths.interim)


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    main()
