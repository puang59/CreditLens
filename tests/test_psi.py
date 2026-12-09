"""Tests for the Population Stability Index."""

import numpy as np
import pandas as pd
import pytest

from creditlens.monitoring.psi import categorical_psi, psi, psi_status, psi_table


def test_identical_distributions_near_zero():
    x = np.random.default_rng(0).normal(size=10_000)
    assert psi(x, x.copy()) == pytest.approx(0.0, abs=1e-9)


def test_same_distribution_different_sample_is_small():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=20_000), rng.normal(size=20_000)) < 0.01


def test_shifted_distribution_above_retrain_threshold():
    rng = np.random.default_rng(0)
    assert psi(rng.normal(size=10_000), rng.normal(loc=1.0, size=10_000)) > 0.25


def test_nans_are_ignored_and_constant_reference_ok():
    x = np.array([1.0, 2.0, np.nan, 3.0] * 100)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-9)
    assert psi(np.ones(100), np.ones(100)) == pytest.approx(0.0, abs=1e-9)
    assert np.isnan(psi(np.array([np.nan]), np.array([1.0])))


def test_categorical_psi():
    ref = pd.Series(["a"] * 50 + ["b"] * 50)
    assert categorical_psi(ref, ref) == pytest.approx(0.0, abs=1e-9)
    assert categorical_psi(ref, pd.Series(["a"] * 90 + ["b"] * 10)) > 0.25


def test_status_and_table():
    assert psi_status(0.05) == "stable"
    assert psi_status(0.2) == "monitor"
    assert psi_status(0.3) == "retrain"
    assert psi_status(float("nan")) == "n/a"
    rng = np.random.default_rng(1)
    ref = pd.DataFrame({"x": rng.normal(size=1000), "c": ["a", "b"] * 500})
    cur = pd.DataFrame({"x": rng.normal(2, size=1000), "c": ["a", "b"] * 500})
    table = psi_table(ref, cur)
    assert table.iloc[0]["feature"] == "x"
    assert table.iloc[0]["status"] == "retrain"


def test_simulate_drift_moves_the_configured_features():
    from creditlens.monitoring.drift import simulate_drift

    rng = np.random.default_rng(0)
    base = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": rng.uniform(5e4, 3e5, 2000),
            "EXT_SOURCE_2": rng.uniform(0, 1, 2000),
            "NAME_INCOME_TYPE": rng.choice(
                ["Working", "Pensioner", "Unemployed"], 2000, p=[0.7, 0.29, 0.01]
            ),
        }
    )
    cur = simulate_drift(base, 42)
    assert cur["AMT_INCOME_TOTAL"].mean() == pytest.approx(base["AMT_INCOME_TOTAL"].mean() * 1.3)
    assert cur["EXT_SOURCE_2"].between(0, 1).all()
    assert (cur["NAME_INCOME_TYPE"] == "Unemployed").mean() > 0.1
    assert psi(base["AMT_INCOME_TOTAL"].to_numpy(), cur["AMT_INCOME_TOTAL"].to_numpy()) > 0.25


def test_simulate_drift_injects_rare_categories_missing_from_the_sample():
    from creditlens.monitoring.drift import simulate_drift

    base = pd.DataFrame({"NAME_INCOME_TYPE": ["Working"] * 900 + ["Pensioner"] * 100})
    cur = simulate_drift(base, 0, ["Working", "Pensioner", "Unemployed", "Maternity leave"])
    share = cur["NAME_INCOME_TYPE"].isin(["Unemployed", "Maternity leave"]).mean()
    assert share == pytest.approx(0.15)
    assert categorical_psi(base["NAME_INCOME_TYPE"], cur["NAME_INCOME_TYPE"]) > 0.25


def test_decision_mix_and_log_loading(tmp_path):
    import json

    from creditlens.monitoring.drift import decision_mix, load_prediction_log

    mix = decision_mix(np.array([0.05, 0.15, 0.5, 0.6]), (0.1, 0.2))
    assert mix == {"APPROVE": 0.25, "REVIEW": 0.25, "REJECT": 0.5}
    log = tmp_path / "p.jsonl"
    log.write_text(
        "\n".join(
            json.dumps({"features": {"a": i}, "pd": 0.1, "decision": "APPROVE"}) for i in range(3)
        )
    )
    df = load_prediction_log(log, ["a", "b"])
    assert len(df) == 3 and df["b"].isna().all()
    (tmp_path / "empty.jsonl").write_text("")
    with pytest.raises(ValueError):
        load_prediction_log(tmp_path / "empty.jsonl", ["a"])


def test_drift_run_flags_simulated_shift(tmp_project):
    import json
    from pathlib import Path

    from creditlens.monitoring import drift

    artifacts = Path(__file__).resolve().parents[1] / "artifacts"
    if not (artifacts / "model.joblib").exists():
        pytest.skip("artifacts/model.joblib not found")
    (tmp_project / "artifacts").symlink_to(artifacts)

    code = drift.run("simulated")
    metrics = tmp_project / "reports" / "metrics"
    summary = json.loads((metrics / "drift_summary.json").read_text())
    table = pd.read_csv(metrics / "psi.csv").set_index("feature")
    # income x1.3 and EXT_SOURCE_2 - 0.1 must be the biggest movers and trigger a retrain review
    assert code == 1
    breached = set(summary["features_over_retrain_threshold"])
    assert {"AMT_INCOME_TOTAL", "EXT_SOURCE_2", "NAME_INCOME_TYPE"} <= breached
    # the shifts partly cancel in the score (more income lowers PD, a lower EXT_SOURCE_2 raises it),
    # so the score moves far less than the inputs do
    assert 0 < table.loc["PD_SCORE", "psi"] < table.loc["EXT_SOURCE_2", "psi"]
    assert summary["decision_mix_current"]["APPROVE"] < summary["decision_mix_reference"]["APPROVE"]
    assert (tmp_project / "reports" / "drift_report.html").stat().st_size > 10_000
