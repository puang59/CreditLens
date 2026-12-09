"""Input / score drift report: Evidently HTML + hand-written PSI table + decision-mix chart.

Default labels arrive months after a loan is booked, so drift in the inputs and in the PD score
(PSI) is the leading indicator; performance is re-measured once labels mature.

Exit code 1 if any feature has PSI > 0.25, so a cron job or CI step can react.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from creditlens.monitoring.psi import psi, psi_status, psi_table

logger = logging.getLogger(__name__)

RETRAIN_PSI = 0.25
SIMULATED_ROWS = 5000
DRIFT_INCOME_FACTOR = 1.3
DRIFT_EXT2_SHIFT = -0.1
DRIFT_INCOME_TYPES = ("Unemployed", "Maternity leave")
DRIFT_INCOME_TYPE_SHARE = 0.15


def simulate_drift(
    base: pd.DataFrame, random_state: int, known_income_types: list[str] | None = None
) -> pd.DataFrame:
    """Drifted batch: income x1.3 (inflation), EXT_SOURCE_2 -0.1, more unemployed/maternity leave.

    known_income_types are the values the model was trained on; they decide which of the
    drift categories can be injected (both are rare, so a small sample may contain neither).
    """
    rng = np.random.default_rng(random_state)
    cur = base.copy().reset_index(drop=True)
    if "AMT_INCOME_TOTAL" in cur:
        cur["AMT_INCOME_TOTAL"] = cur["AMT_INCOME_TOTAL"] * DRIFT_INCOME_FACTOR
    if "EXT_SOURCE_2" in cur:
        cur["EXT_SOURCE_2"] = (cur["EXT_SOURCE_2"] + DRIFT_EXT2_SHIFT).clip(0, 1)
    if "NAME_INCOME_TYPE" in cur:
        known = set(known_income_types or base["NAME_INCOME_TYPE"].dropna())
        present = [t for t in DRIFT_INCOME_TYPES if t in known]
        if present:
            n = int(DRIFT_INCOME_TYPE_SHARE * len(cur))
            idx = rng.choice(len(cur), size=n, replace=False)
            cur.loc[idx, "NAME_INCOME_TYPE"] = rng.choice(present, size=n)
    return cur


def load_prediction_log(path: Path, feature_cols: list[str]) -> pd.DataFrame:
    """Read the API's JSONL prediction log into a DataFrame of features + pd + decision."""
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} has no predictions to analyse")
    df = pd.DataFrame(
        [{**r.get("features", {}), "pd": r["pd"], "decision": r["decision"]} for r in rows]
    )
    for col in feature_cols:
        if col not in df:
            df[col] = np.nan
    return df


def decision_mix(pds: np.ndarray, band: tuple[float, float]) -> dict[str, float]:
    """Share of APPROVE / REVIEW / REJECT for an array of PDs."""
    from creditlens.models.threshold import decide_many

    d = decide_many(pds, band)
    return {k: float(np.mean(d == k)) for k in ("APPROVE", "REVIEW", "REJECT")}


def evidently_report(reference: pd.DataFrame, current: pd.DataFrame, out: Path) -> None:
    """Evidently DataDriftPreset HTML report, using the installed version's API."""
    import evidently

    version = tuple(int(p) for p in evidently.__version__.split(".")[:2])
    if version >= (0, 7):
        from evidently import Report
        from evidently.presets import DataDriftPreset

        Report([DataDriftPreset()]).run(current_data=current, reference_data=reference).save_html(
            str(out)
        )
    else:  # pragma: no cover - legacy API
        from evidently.metric_preset import DataDriftPreset
        from evidently.report import Report

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference, current_data=current)
        report.save_html(str(out))


def mix_figure(ref_mix: dict, cur_mix: dict, out: Path) -> None:  # pragma: no cover - plotting
    """Grouped bar chart of the decision mix, reference vs current."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(ref_mix)
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar(x - 0.2, [ref_mix[k] * 100 for k in labels], 0.4, label="reference")
    ax.bar(x + 0.2, [cur_mix[k] * 100 for k in labels], 0.4, label="current")
    ax.set_xticks(x, labels)
    ax.set_ylabel("% of applications")
    ax.set_title("Decision mix: reference vs current")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def run(current_mode: str) -> int:
    """Build the drift reports; return the process exit code."""
    import joblib

    from creditlens.config import get_config

    cfg = get_config()
    art = cfg.paths.artifacts
    meta = json.loads((art / "metadata.json").read_text())
    cols = [f["name"] for f in meta["input_schema"]]
    band = tuple(meta["band"])
    model = joblib.load(art / "model.joblib")
    reference = pd.read_parquet(art / "reference_sample.parquet")[cols]

    if current_mode == "simulated":
        base = pd.read_parquet(art / "quality_holdout.parquet")[cols]
        schema = {f["name"]: f for f in meta["input_schema"]}
        income_types = schema.get("NAME_INCOME_TYPE", {}).get("categories")
        current = simulate_drift(base, cfg.random_state, income_types)
        current_pd = model.predict_proba(current)[:, 1]
    else:
        import os

        log_path = Path(os.environ.get("PREDICTION_LOG_PATH", "logs/predictions.jsonl"))
        logged = load_prediction_log(log_path, cols)
        current, current_pd = logged[cols], logged["pd"].to_numpy(float)

    reference_pd = model.predict_proba(reference)[:, 1]
    table = psi_table(reference, current)
    score_psi = psi(reference_pd, current_pd)
    table = pd.concat(
        [
            table,
            pd.DataFrame(
                [
                    {
                        "feature": "PD_SCORE",
                        "type": "score",
                        "psi": score_psi,
                        "status": psi_status(score_psi),
                    }
                ]
            ),
        ],
        ignore_index=True,
    )
    for d in (cfg.paths.metrics, cfg.paths.figures):
        d.mkdir(parents=True, exist_ok=True)
    table.to_csv(cfg.paths.metrics / "psi.csv", index=False)

    ref_eval = reference.assign(PD_SCORE=reference_pd)
    cur_eval = current.reset_index(drop=True).assign(PD_SCORE=current_pd)
    evidently_report(ref_eval, cur_eval, cfg.paths.reports / "drift_report.html")
    ref_mix, cur_mix = decision_mix(reference_pd, band), decision_mix(current_pd, band)
    mix_figure(ref_mix, cur_mix, cfg.paths.figures / "drift_decision_mix.png")

    features_only = table[table["type"] != "score"]
    breached = features_only.loc[features_only["psi"] > RETRAIN_PSI, "feature"].tolist()
    summary = {
        "mode": current_mode,
        "n_reference": len(reference),
        "n_current": len(current),
        "score_psi": score_psi,
        "decision_mix_reference": ref_mix,
        "decision_mix_current": cur_mix,
        "features_over_retrain_threshold": breached,
    }
    (cfg.paths.metrics / "drift_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("PSI (top 8):\n%s", table.head(8).round(4).to_string(index=False))
    logger.info("Decision mix ref %s -> current %s", ref_mix, cur_mix)
    if breached:
        logger.warning("PSI > %.2f for %s: retraining review triggered", RETRAIN_PSI, breached)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:  # pragma: no cover - CLI
    """CLI entry point."""
    from creditlens.config import setup_logging

    setup_logging()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--current", choices=["logs", "simulated"], default="simulated")
    args = parser.parse_args(argv)
    return run(args.current)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
