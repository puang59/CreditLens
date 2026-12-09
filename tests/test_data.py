"""Tests for ingestion, validation and splitting on synthetic data."""

import numpy as np
import pandas as pd
import pytest

from creditlens.data.ingest import downcast, memory_mb
from creditlens.data.split import check_split, make_split
from creditlens.data.validate import (
    DataValidationError,
    check_application,
    check_required_columns,
    table_summary,
)


@pytest.fixture
def app_df() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n = 2000
    return pd.DataFrame(
        {
            "SK_ID_CURR": np.arange(100000, 100000 + n),
            "TARGET": (rng.random(n) < 0.08).astype(int),
            "AMT_INCOME_TOTAL": rng.uniform(1e4, 1e6, n),
            "AMT_CREDIT": rng.uniform(1e4, 2e6, n),
            "DAYS_BIRTH": -rng.integers(7000, 25000, n),
        }
    )


def test_downcast_shrinks_memory_and_keeps_values(app_df):
    out = downcast(app_df)
    assert out["AMT_INCOME_TOTAL"].dtype == np.float32
    assert out["SK_ID_CURR"].dtype == np.int32
    assert out["TARGET"].dtype == np.int8
    assert memory_mb(out) < memory_mb(app_df)
    np.testing.assert_array_equal(out["SK_ID_CURR"], app_df["SK_ID_CURR"])


def test_check_application_passes_on_clean_data(app_df):
    check_application(app_df, "SK_ID_CURR", "TARGET")


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda d: d.assign(TARGET=d["TARGET"].replace({0: 2})), "outside"),
        (lambda d: d.assign(AMT_INCOME_TOTAL=-1.0), "AMT_INCOME_TOTAL"),
        (lambda d: d.assign(DAYS_BIRTH=5), "DAYS_BIRTH"),
        (lambda d: d.assign(SK_ID_CURR=1), "unique"),
    ],
)
def test_check_application_raises(app_df, mutate, msg):
    with pytest.raises(DataValidationError, match=msg):
        check_application(mutate(app_df), "SK_ID_CURR", "TARGET")


def test_required_columns_missing_raises(app_df):
    with pytest.raises(DataValidationError, match="EXT_SOURCE_1"):
        check_required_columns(app_df, "application_train")


def test_table_summary_counts_nulls(app_df):
    df = app_df.copy()
    df.loc[:9, "AMT_CREDIT"] = np.nan
    summary = table_summary(df)
    assert summary["rows"] == len(df)
    assert summary["cols_with_nulls"] == 1


def test_split_is_disjoint_complete_and_stratified(app_df):
    split = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    rates = check_split(split, app_df, "SK_ID_CURR", "TARGET")
    counts = split["split"].value_counts(normalize=True)
    assert counts["train"] == pytest.approx(0.70, abs=0.01)
    assert counts["val"] == pytest.approx(0.15, abs=0.01)
    assert set(rates) == {"train", "val", "test"}


def test_split_is_reproducible(app_df):
    a = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    b = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    pd.testing.assert_frame_equal(a, b)


def test_exclude_rows_drops_configured_values():
    from creditlens.data.split import exclude_rows

    df = pd.DataFrame({"CODE_GENDER": ["M", "F", "XNA", "F"], "x": range(4)})
    out = exclude_rows(df, {"CODE_GENDER": ["XNA"]})
    assert out["CODE_GENDER"].tolist() == ["M", "F", "F"]


def test_ingest_table_writes_downcast_parquet(tmp_path, app_df):
    from creditlens.data.ingest import ingest_table

    raw, interim = tmp_path / "raw", tmp_path / "interim"
    raw.mkdir()
    app_df.to_csv(raw / "application_train.csv", index=False)
    df = ingest_table("application_train", raw, interim)
    back = pd.read_parquet(interim / "application_train.parquet")
    assert back.shape == app_df.shape
    assert df["AMT_CREDIT"].dtype == np.float32
    with pytest.raises(FileNotFoundError, match="make download"):
        ingest_table("bureau", raw, interim)


def _write_valid_interim(d, app_df):
    from creditlens.data.validate import REQUIRED_COLUMNS

    d.mkdir(parents=True, exist_ok=True)
    for table, cols in REQUIRED_COLUMNS.items():
        if table == "application_train":
            extra = {c: 1.0 for c in cols if c not in app_df}
            df = app_df.assign(**{**extra, "CODE_GENDER": "F", "DAYS_EMPLOYED": -100})
        else:
            df = pd.DataFrame({c: [1, 2] for c in cols})
        df.to_parquet(d / f"{table}.parquet")


def test_validate_all_reports_every_table(tmp_path, app_df):
    from creditlens.data.validate import REQUIRED_COLUMNS, validate_all

    _write_valid_interim(tmp_path, app_df)
    report = validate_all(tmp_path, "SK_ID_CURR", "TARGET")
    assert set(report["tables"]) == set(REQUIRED_COLUMNS)
    assert report["target_rate"] == pytest.approx(app_df["TARGET"].mean(), abs=1e-5)


def test_validate_all_stops_on_bad_target(tmp_path, app_df):
    from creditlens.data.validate import validate_all

    _write_valid_interim(tmp_path, app_df.assign(TARGET=2))
    with pytest.raises(DataValidationError, match="TARGET"):
        validate_all(tmp_path, "SK_ID_CURR", "TARGET")


def test_load_split_reads_only_its_rows(tmp_project, app_df, caplog):
    from creditlens.data.split import SPLIT_FILE, load_split, load_split_ids

    processed = tmp_project / "data" / "processed"
    processed.mkdir(parents=True)
    split_df = make_split(app_df, "SK_ID_CURR", "TARGET", 0.15, 0.15, 42)
    split_df.to_parquet(processed / SPLIT_FILE)
    app_df.to_parquet(processed / "features_full.parquet")

    val = load_split("val")
    assert set(val["SK_ID_CURR"]) == set(split_df.loc[split_df.split == "val", "SK_ID_CURR"])
    with caplog.at_level("WARNING"):
        load_split_ids("test")
    assert "LOCKED TEST" in caplog.text
    with pytest.raises(ValueError, match="unknown split"):
        load_split_ids("holdout")


def test_rebuild_samples_follows_committed_ids(app_df, tmp_path):
    from creditlens.data.samples import rebuild_samples, save_sample_ids

    ids_path = tmp_path / "ids.csv"
    save_sample_ids(
        app_df["SK_ID_CURR"].iloc[[5, 1]], app_df["SK_ID_CURR"].iloc[[9, 3, 7]], ids_path
    )
    ids = pd.read_csv(ids_path)
    cols = ["AMT_INCOME_TOTAL", "DAYS_BIRTH"]
    reference, holdout = rebuild_samples(app_df, ids, cols, "SK_ID_CURR", "TARGET")
    assert list(reference.columns) == cols and len(reference) == 2
    assert list(holdout.columns) == [*cols, "TARGET"]
    # rows come back in the committed order, with float32 like the ingested data
    expected = app_df.iloc[[9, 3, 7]]
    np.testing.assert_allclose(holdout["AMT_INCOME_TOTAL"], expected["AMT_INCOME_TOTAL"], rtol=1e-6)
    assert holdout["TARGET"].tolist() == expected["TARGET"].tolist()
    assert reference["AMT_INCOME_TOTAL"].dtype == np.float32

    with pytest.raises(ValueError, match="not in application_train"):
        rebuild_samples(app_df.iloc[:3], ids, cols, "SK_ID_CURR", "TARGET")
