"""DuckDB aggregates on tiny hand-checked tables."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from creditlens.features.sql_features import build_features

NAN = np.nan


@pytest.fixture
def interim(tmp_project):
    d = tmp_project / "data" / "interim"
    d.mkdir(parents=True)
    pd.DataFrame({"SK_ID_CURR": [1, 2, 3], "TARGET": [0, 1, 0]}).to_parquet(
        d / "application_train.parquet"
    )
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 2],
            "SK_ID_BUREAU": [10, 11, 12],
            "CREDIT_ACTIVE": ["Active", "Closed", "Active"],
            "DAYS_CREDIT": [-100, -500, -50],
            "CREDIT_DAY_OVERDUE": [0, 5, 0],
            "DAYS_CREDIT_ENDDATE": [200, -300, 50],
            "AMT_CREDIT_SUM": [100.0, 100.0, 0.0],
            "AMT_CREDIT_SUM_DEBT": [50.0, 0.0, 0.0],
        }
    ).to_parquet(d / "bureau.parquet")
    pd.DataFrame(
        {
            "SK_ID_PREV": [20, 21],
            "SK_ID_CURR": [1, 1],
            "NAME_CONTRACT_STATUS": ["Approved", "Refused"],
            "AMT_APPLICATION": [100.0, 10.0],
            "AMT_CREDIT": [50.0, 0.0],
            "DAYS_DECISION": [-30, -400],
        }
    ).to_parquet(d / "previous_application.parquet")
    pd.DataFrame(
        {
            "SK_ID_CURR": [1, 1, 1],
            "SK_ID_PREV": [20, 20, 20],
            "DAYS_INSTALMENT": [-90.0, -60.0, -30.0],
            "DAYS_ENTRY_PAYMENT": [-85.0, -62.0, NAN],  # 5 days late, 2 early, never paid
            "AMT_INSTALMENT": [100.0, 100.0, 100.0],
            "AMT_PAYMENT": [90.0, 120.0, NAN],
        }
    ).to_parquet(d / "installments_payments.parquet")
    return d


@pytest.fixture
def features(interim, tmp_project):
    df, stats = build_features(interim, tmp_project / "sql", "SK_ID_CURR")
    return df.set_index("SK_ID_CURR"), stats


def test_one_row_per_applicant_and_coverage(features):
    df, stats = features
    assert list(df.index) == [1, 2, 3]
    assert stats["sources"]["bureau"]["join_coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert stats["sources"]["prev"]["join_coverage"] == pytest.approx(1 / 3, abs=1e-4)
    assert df.loc[3].filter(like="bureau_").isna().all()


def test_bureau_aggregates(features):
    b = features[0].loc[1]
    assert b["bureau_loan_count"] == 2
    assert b["bureau_active_count"] == 1 and b["bureau_closed_count"] == 1
    assert b["bureau_max_overdue_days"] == 5 and b["bureau_any_overdue"] == 1
    assert b["bureau_debt_ratio"] == pytest.approx(0.25)
    assert b["bureau_min_days_credit"] == -100  # most recent credit
    # zero total credit gives a NULL ratio, not a division error
    assert np.isnan(features[0].loc[2, "bureau_debt_ratio"])


def test_previous_application_aggregates(features):
    p = features[0].loc[1]
    assert p["prev_app_count"] == 2
    assert p["prev_refused_ratio"] == pytest.approx(0.5)
    assert p["prev_avg_app_credit_ratio"] == pytest.approx(2.0)  # the AMT_CREDIT=0 row is NULL
    assert p["prev_days_since_last_decision"] == -30


def test_installment_nulls_are_not_counted_as_on_time(features):
    i = features[0].loc[1]
    assert i["inst_count"] == 3
    assert i["inst_max_days_late"] == 5
    # the unpaid instalment is excluded, not treated as 0 days late
    assert i["inst_avg_days_late"] == pytest.approx(2.5)
    assert i["inst_late_ratio"] == pytest.approx(0.5)
    assert i["inst_total_underpaid"] == pytest.approx(10.0)
