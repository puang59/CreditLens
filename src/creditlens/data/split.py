"""Stratified train/val/test split on TARGET; only the ID lists are persisted."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from creditlens.config import get_config, setup_logging

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SPLIT_FILE = "split_ids.parquet"


def make_split(
    df: pd.DataFrame,
    id_col: str,
    target: str,
    val_size: float,
    test_size: float,
    random_state: int,
) -> pd.DataFrame:
    """Return a DataFrame [id_col, split] from two stratified train_test_split calls."""
    rest, test = train_test_split(
        df[[id_col, target]], test_size=test_size, stratify=df[target], random_state=random_state
    )
    val_frac_of_rest = val_size / (1.0 - test_size)
    train, val = train_test_split(
        rest, test_size=val_frac_of_rest, stratify=rest[target], random_state=random_state
    )
    parts = [
        pd.DataFrame({id_col: part[id_col].to_numpy(), "split": name})
        for name, part in (("train", train), ("val", val), ("test", test))
    ]
    return pd.concat(parts, ignore_index=True)


def exclude_rows(df: pd.DataFrame, exclude_values: dict[str, list[str]]) -> pd.DataFrame:
    """Drop rows whose column value is in the configured exclusion list."""
    mask = pd.Series(False, index=df.index)
    for col, values in exclude_values.items():
        hit = df[col].isin(values)
        logger.info("Excluding %d rows where %s in %s", int(hit.sum()), col, values)
        mask |= hit
    return df.loc[~mask].reset_index(drop=True)


def check_split(split_df: pd.DataFrame, df: pd.DataFrame, id_col: str, target: str) -> dict:
    """Assert no overlap, full coverage and similar target rates; return the rates."""
    ids = {s: set(split_df.loc[split_df["split"] == s, id_col]) for s in SPLITS}
    assert not ids["train"] & ids["val"], "train/val overlap"
    assert not ids["train"] & ids["test"], "train/test overlap"
    assert not ids["val"] & ids["test"], "val/test overlap"
    assert set().union(*ids.values()) == set(df[id_col]), "split does not cover all IDs"
    merged = split_df.merge(df[[id_col, target]], on=id_col)
    rates = merged.groupby("split")[target].mean().to_dict()
    overall = df[target].mean()
    for name, rate in rates.items():
        assert abs(rate - overall) <= 0.005, f"{name} target rate {rate:.4f} vs {overall:.4f}"
    return {k: float(v) for k, v in rates.items()}


def split_path() -> Path:
    """Path of the persisted split ID file."""
    return get_config().paths.processed / SPLIT_FILE


def load_split_ids(name: str) -> pd.Series:
    """Return the IDs belonging to a split; warns loudly when the locked TEST split is read."""
    if name not in SPLITS:
        raise ValueError(f"unknown split {name!r}; expected one of {SPLITS}")
    if name == "test":
        logger.warning("Loading the LOCKED TEST split. Only final evaluation may do this.")
    cfg = get_config()
    ids = pd.read_parquet(split_path())
    return ids.loc[ids["split"] == name, cfg.data.id_col]


def load_split(name: str, source: Path | None = None) -> pd.DataFrame:
    """Load the rows of a split from features_full.parquet (or a given parquet file)."""
    cfg = get_config()
    source = source or cfg.paths.processed / "features_full.parquet"
    ids = load_split_ids(name)
    df = pd.read_parquet(source)
    return df[df[cfg.data.id_col].isin(ids)].reset_index(drop=True)


def main() -> None:
    """Create and save the split ID file."""
    cfg = get_config()
    id_col, target = cfg.data.id_col, cfg.data.target
    excl = cfg.data.exclude_values
    df = pd.read_parquet(
        cfg.paths.interim / "application_train.parquet", columns=[id_col, target, *excl]
    )
    df = exclude_rows(df, excl)
    split_df = make_split(
        df,
        id_col,
        target,
        cfg.data.split.val,
        cfg.data.split.test,
        cfg.random_state,
    )
    rates = check_split(split_df, df, id_col, target)
    cfg.paths.processed.mkdir(parents=True, exist_ok=True)
    split_df.to_parquet(split_path(), index=False)
    counts = split_df["split"].value_counts().to_dict()
    logger.info(
        "Split sizes %s; target rates %s", counts, {k: round(v, 4) for k, v in rates.items()}
    )


if __name__ == "__main__":  # pragma: no cover
    setup_logging()
    main()
