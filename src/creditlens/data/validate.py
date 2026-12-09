"""Explicit data-quality checks on the interim tables; raises on any failure."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from creditlens.config import get_config, setup_logging

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: dict[str, list[str]] = {
    "application_train": [
        "SK_ID_CURR",
        "TARGET",
        "AMT_INCOME_TOTAL",
        "AMT_CREDIT",
        "AMT_ANNUITY",
        "AMT_GOODS_PRICE",
        "DAYS_BIRTH",
        "DAYS_EMPLOYED",
        "CODE_GENDER",
        "EXT_SOURCE_1",
        "EXT_SOURCE_2",
        "EXT_SOURCE_3",
    ],
    "bureau": [
        "SK_ID_CURR",
        "SK_ID_BUREAU",
        "CREDIT_ACTIVE",
        "DAYS_CREDIT",
        "CREDIT_DAY_OVERDUE",
        "DAYS_CREDIT_ENDDATE",
        "AMT_CREDIT_SUM",
        "AMT_CREDIT_SUM_DEBT",
    ],
    "previous_application": [
        "SK_ID_PREV",
        "SK_ID_CURR",
        "NAME_CONTRACT_STATUS",
        "AMT_APPLICATION",
        "AMT_CREDIT",
        "DAYS_DECISION",
    ],
    "installments_payments": [
        "SK_ID_PREV",
        "SK_ID_CURR",
        "DAYS_INSTALMENT",
        "DAYS_ENTRY_PAYMENT",
        "AMT_INSTALMENT",
        "AMT_PAYMENT",
    ],
}


class DataValidationError(ValueError):
    """Raised when a data-quality check fails."""


def check_required_columns(df: pd.DataFrame, table: str) -> None:
    """Raise if any required column is missing from the table."""
    missing = sorted(set(REQUIRED_COLUMNS.get(table, [])) - set(df.columns))
    if missing:
        raise DataValidationError(f"{table}: missing required columns {missing}")


def check_application(df: pd.DataFrame, id_col: str, target: str) -> None:
    """Run row-level checks on application_train."""
    failures: list[str] = []
    if not df[id_col].is_unique:
        failures.append(f"{id_col} is not unique")
    if df[target].isna().any():
        failures.append(f"{target} has nulls")
    if not df[target].isin([0, 1]).all():
        failures.append(f"{target} has values outside {{0, 1}}")
    if not (df["AMT_INCOME_TOTAL"] > 0).all():
        failures.append("AMT_INCOME_TOTAL must be > 0")
    if not (df["AMT_CREDIT"] > 0).all():
        failures.append("AMT_CREDIT must be > 0")
    if not (df["DAYS_BIRTH"] < 0).all():
        failures.append("DAYS_BIRTH must be < 0")
    if failures:
        raise DataValidationError("application_train: " + "; ".join(failures))


def table_summary(df: pd.DataFrame) -> dict:
    """Summarise row count and null percentages for a table."""
    null_pct = (df.isna().mean() * 100).round(2)
    return {
        "rows": int(len(df)),
        "cols": int(df.shape[1]),
        "overall_null_pct": round(float(df.isna().to_numpy().mean() * 100), 2),
        "cols_with_nulls": int((null_pct > 0).sum()),
        "top_null_pct": null_pct.sort_values(ascending=False).head(10).to_dict(),
    }


def validate_all(interim_dir: Path, id_col: str, target: str) -> dict:
    """Validate all interim tables and return a summary report."""
    report: dict = {"tables": {}}
    for table in REQUIRED_COLUMNS:
        df = pd.read_parquet(interim_dir / f"{table}.parquet")
        check_required_columns(df, table)
        if table == "application_train":
            check_application(df, id_col, target)
            report["target_rate"] = round(float(df[target].mean()), 5)
        report["tables"][table] = table_summary(df)
        logger.info("%s: %d rows passed validation", table, len(df))
    return report


def main() -> None:
    """Validate interim data and write reports/metrics/data_validation.json."""
    cfg = get_config()
    report = validate_all(cfg.paths.interim, cfg.data.id_col, cfg.data.target)
    cfg.paths.metrics.mkdir(parents=True, exist_ok=True)
    out = cfg.paths.metrics / "data_validation.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Target rate %.4f; report written to %s", report["target_rate"], out)


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    main()
