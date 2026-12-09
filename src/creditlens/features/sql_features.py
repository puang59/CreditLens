"""Build auxiliary-table aggregates with DuckDB SQL and join them onto application_train."""

from __future__ import annotations

import logging
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from creditlens.config import get_config, setup_logging

logger = logging.getLogger(__name__)

SQL_SOURCES: dict[str, str] = {
    "bureau": "bureau_features.sql",
    "prev": "prev_app_features.sql",
    "inst": "installments_features.sql",
}
VIEW_TABLES = ("application_train", "bureau", "previous_application", "installments_payments")


def connect(interim_dir: Path) -> duckdb.DuckDBPyConnection:
    """Open an in-memory DuckDB with a view per interim parquet file."""
    con = duckdb.connect()
    for table in VIEW_TABLES:
        path = (interim_dir / f"{table}.parquet").as_posix()
        con.execute(f"CREATE VIEW {table} AS SELECT * FROM read_parquet('{path}')")
    return con


def run_sql_file(con: duckdb.DuckDBPyConnection, sql_path: Path) -> pd.DataFrame:
    """Execute a .sql file and return its result as a DataFrame."""
    query = sql_path.read_text().strip().rstrip(";")
    return con.execute(query).df()


def _to_float32(df: pd.DataFrame, skip: str) -> pd.DataFrame:
    """Cast float64 columns (except skip) to float32 to keep memory down."""
    f64 = [c for c in df.columns if c != skip and df[c].dtype == np.float64]
    return df.astype(dict.fromkeys(f64, np.float32))


def build_features(interim_dir: Path, sql_dir: Path, id_col: str) -> tuple[pd.DataFrame, dict]:
    """Return application_train with all SQL aggregates left-joined, plus coverage stats."""
    con = connect(interim_dir)
    base = pd.read_parquet(interim_dir / "application_train.parquet")
    stats: dict = {"base_rows": len(base), "base_cols": base.shape[1], "sources": {}}
    out = base
    for prefix, fname in SQL_SOURCES.items():
        agg = _to_float32(run_sql_file(con, sql_dir / fname), skip=id_col)
        assert agg[id_col].is_unique, f"{fname} must return one row per {id_col}"
        coverage = float(base[id_col].isin(agg[id_col]).mean())
        out = out.merge(agg, on=id_col, how="left", validate="one_to_one")
        n_added = agg.shape[1] - 1
        stats["sources"][prefix] = {"features_added": n_added, "join_coverage": round(coverage, 4)}
        logger.info(
            "%-6s +%2d features, %.1f%% of applicants covered", prefix, n_added, 100 * coverage
        )
    con.close()
    assert len(out) == len(base), "left joins must not change the row count"
    stats["final_cols"] = out.shape[1]
    return out, stats


def main() -> None:
    """Build and save data/processed/features_full.parquet."""
    cfg = get_config()
    df, stats = build_features(cfg.paths.interim, cfg.paths.sql, cfg.data.id_col)
    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.processed / "features_full.parquet"
    df.to_parquet(out, index=False)
    logger.info("Saved %s: %d rows x %d cols", out, *df.shape)


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    main()
