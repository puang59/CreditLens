# CreditLens

[![CI](https://github.com/puang59/CreditLens/actions/workflows/ci.yml/badge.svg)](https://github.com/puang59/CreditLens/actions/workflows/ci.yml)
[![Deploy](https://github.com/puang59/CreditLens/actions/workflows/deploy.yml/badge.svg)](https://github.com/puang59/CreditLens/actions/workflows/deploy.yml)
![coverage](https://img.shields.io/badge/coverage-83%25-brightgreen)
![python](https://img.shields.io/badge/python-3.11-blue)
[![license](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

**Loan default prediction as a service:** a well-calibrated probability of default, an
APPROVE / REVIEW / REJECT decision set by business costs rather than a 0.5 cutoff, and the top
three reasons behind every score.

- **Live API (Swagger):** https://creditlens-api-2stwmmnkxq-el.a.run.app/docs
- **Live UI (Streamlit):** https://creditlens-ui-2stwmmnkxq-el.a.run.app

Both run on Cloud Run with `min-instances 0`, so the first request after a quiet spell takes a few
seconds while a container starts.

![demo](docs/demo.gif) <!-- TODO: record docs/demo.gif -->

---

## The problem

A lender loses most of the principal when a borrower defaults, but only the margin when it turns a
good customer away. So the right question isn't "will this person default?" (with 8% defaults,
saying *no* to that question is 92% accurate and useless). It is: **what is the probability
of default, and at what probability does declining cost less than lending?** CreditLens answers
both, explains each score, and is watched for drift once deployed.

## Architecture

```mermaid
flowchart LR
    A[Kaggle CSVs] --> B[Parquet<br/>downcast + validate]
    B --> C[DuckDB SQL<br/>bureau / prev apps / instalments]
    C --> D[sklearn Pipeline<br/>engineering + preprocessing]
    D --> E[LightGBM<br/>Optuna, 5-fold CV]
    E --> F[Calibration check<br/>isotonic / sigmoid / none]
    F --> G[Cost-based threshold<br/>+ review band]
    G --> H[(MLflow registry<br/>champion alias)]
    H --> I[Export: 30-field<br/>monotone serving model]
    I --> J[Docker] --> K[Cloud Run<br/>FastAPI]
    K --> L[Streamlit UI]
    K --> M[Prediction log] --> N[PSI + Evidently<br/>weekly drift job] --> O{{Retrain review}}
    P[GitHub Actions CI<br/>tests + quality gate] --> J
```

## Data and EDA highlights

[Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk): 307,511
applicants, 122 application fields, plus 1.7M bureau records, 1.7M previous applications and
13.6M instalment payments. EDA runs on the training split only
([`notebooks/01_eda.ipynb`](notebooks/01_eda.ipynb)).

- **8.07% default** (1 : 11.4). Accuracy is meaningless, so models are ranked on ROC-AUC, PR-AUC
  and KS, with Brier for calibration.
- **`DAYS_EMPLOYED = 365243` is a sentinel on 18% of rows**, almost all pensioners. They default
  at 5.4% vs 8.7%, so it becomes a flag rather than an outlier to clip.
- **The three external scores dominate** (Spearman ρ −0.15 to −0.17 with default, rank-biserial
  effect −0.31 to −0.36). Every other single field has |ρ| ≤ 0.08, so the signal is spread thin,
  which suits tree ensembles.
- **Risk falls steadily with age** (11.4% at 20–30 → 4.9% at 60–70) and with education
  (10.7% lower secondary → 1.8% academic degree).
- **Statistical vs practical significance:** with n ≈ 215k, 83% of fields are "significant", but
  64% of them have |effect| < 0.05. 10 columns that are >60% empty *and* weak are dropped.

| | |
|---|---|
| ![](reports/figures/eda_days_employed.png) | ![](reports/figures/eda_ext_source_kde.png) |

## Feature engineering

History tables are aggregated per applicant in DuckDB ([`sql/`](sql)). Every `DAYS_*` value there
is relative to the application, so only pre-application history is used. Recent repayment
behaviour comes from a window function, with unpaid instalments kept as NULL rather than quietly
counted as on time:

```sql
WITH pay AS (
    SELECT SK_ID_CURR,
           DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS days_late,
           AMT_INSTALMENT - AMT_PAYMENT         AS amt_short,
           ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR ORDER BY DAYS_INSTALMENT DESC) AS recency_rank
    FROM installments_payments
), clean AS (
    SELECT *,
           -- DuckDB's GREATEST ignores NULLs, so a missing payment must be guarded explicitly
           CASE WHEN days_late IS NULL THEN NULL ELSE GREATEST(days_late, 0) END AS days_late_pos
    FROM pay
)
SELECT SK_ID_CURR,
       AVG(CASE WHEN recency_rank <= 12 THEN days_late_pos END) AS inst_avg_days_late_last12,
       ...
```

Domain ratios are built inside the sklearn pipeline, so training and serving share the same code:

| Feature | Definition | Why |
|---|---|---|
| `CREDIT_INCOME_RATIO` | credit / income | leverage |
| `ANNUITY_INCOME_RATIO` | annuity / income | payment burden |
| `CREDIT_TERM` | annuity / credit | implied repayment speed |
| `GOODS_CREDIT_RATIO` | goods price / credit | how much of the loan is not tied to goods |
| `EMPLOYED_TO_AGE` | days employed / age in days | job stability |
| `EXT_SOURCE_MEAN/MIN/STD/PROD` | NaN-aware stats over the 3 external scores | the top signal, made robust to gaps |
| `DAYS_EMPLOYED_ANOM` | 1 if `DAYS_EMPLOYED == 365243` | keeps the pensioner signal |

All divisions go through `safe_divide`, which turns ±inf into NaN.

## Results

Validation split (46,126 applicants). The ladder used each model's defaults, early-stopped on VAL AUC
([`notebooks/03_model_comparison.ipynb`](notebooks/03_model_comparison.ipynb)).

| Model | ROC-AUC | PR-AUC | KS | Gini | Brier |
|---|---|---|---|---|---|
| Dummy (base rate) | 0.500 | 0.081 | 0.000 | 0.000 | 0.0742 |
| Logistic regression (balanced) | 0.764 | 0.245 | 0.397 | 0.528 | 0.1975 |
| Random forest (balanced) | 0.763 | 0.248 | 0.394 | 0.526 | 0.1514 |
| XGBoost | 0.781 | 0.273 | 0.424 | 0.562 | 0.0663 |
| LightGBM, application only | 0.771 | 0.256 | 0.406 | 0.543 | 0.0672 |
| LightGBM, + SQL history | 0.783 | 0.274 | 0.422 | 0.567 | 0.0663 |
| **LightGBM, + SQL history, tuned** | **0.785** | **0.278** | **0.429** | **0.571** | **0.0661** |
| Serving model (30 fields, monotone)¹ | 0.768 | 0.247 | — | 0.536 | 0.0677 |

¹ on VAL half B (23,063 applicants), the half held out from calibration.

**Locked test split (46,127 applicants), 95% bootstrap CIs:**

| Model | ROC-AUC | PR-AUC | KS | Gini | Brier |
|---|---|---|---|---|---|
| Research model (`creditlens-lgbm` v1, champion) | **0.785** [0.777, 0.792] | 0.285 [0.272, 0.300] | 0.430 [0.416, 0.446] | 0.569 | 0.0658 |
| Serving model (`creditlens-serving` v2) | **0.771** [0.764, 0.778] | 0.264 [0.252, 0.278] | 0.408 [0.396, 0.425] | 0.542 | 0.0669 |

Test AUC matches validation (0.7847 vs 0.7853), so 60 Optuna trials on CV did not overfit.

| | |
|---|---|
| ![](reports/figures/model_ladder.png) | ![](reports/figures/roc_pr_test.png) |

## Key decisions and trade-offs

- **Metric choice.** ROC-AUC and KS for ranking, PR-AUC because positives are rare, Brier and a
  reliability curve because the PD itself drives the decision. Never accuracy.
- **Class imbalance: leave it alone.** `scale_pos_weight` cost 0.003 AUC and wrecked calibration
  (Brier 0.066 → 0.177). SMOTE was a no-op (AUC 0.7834 vs 0.7833): it gave 100% of synthetic rows
  fractional values in 201 binary columns, so the trees could tell them apart. The cost asymmetry
  is handled in the threshold instead.
- **Calibration was tested, then not applied.** Isotonic and sigmoid were fit on VAL half A and
  compared on half B. The raw LightGBM was already calibrated (mean PD 7.98% vs 8.07% observed),
  and isotonic made held-out Brier *worse* (0.06667 → 0.06693) and PR-AUC lower (0.263 → 0.252),
  so the raw probabilities are served. The check re-runs on every retrain.
  ![](reports/figures/reliability_before_after.png)
- **Cost-based threshold.** With a missed default costing 5× a lost good customer, expected cost
  bottoms out at t\* = 0.14 (research model), close to the 1/6 that theory predicts for calibrated
  scores. That cuts test cost by **17%** vs t = 0.5, which approves 99.4% of people and catches 4%
  of defaults. PDs within ±0.05 of t\* go to human REVIEW. The cutoff moves to 0.35 at 2:1 and 0.10 at 10:1.
  ![](reports/figures/cost_vs_threshold.png)
- **A reduced serving model.** An API caller can't send bureau or instalment history, and there's no
  feature store to look it up by ID, so the served model takes the 30 most important
  application-form fields. That costs 0.014 test AUC. The fix is a feature store (see Future work).
- **Monotone constraints.** A behavioural test caught the serving model raising PD for 58% of
  applicants when their income doubled (the data has a real inverted U). LightGBM monotone
  constraints on income, the external scores and the two income ratios fix it, at a cost of 0.0009 AUC.
- **No leakage, by construction.** History tables only hold pre-application records. IDs are split
  once (stratified 70/15/15, seed 42), and every imputer, encoder, sampler and model is fit on
  TRAIN inside one pipeline. Calibration and threshold choices use separate halves of VAL.
- **Locked test set.** `load_split("test")` logs a warning, and `final_eval.py` refuses to re-score
  TEST without `--force`. The serving model was exported twice, before and after the monotone
  constraint; that decision was made on VAL, and both test scores are in the git history (0.7722 → 0.7711).

## Explainability

Reason codes are exact TreeSHAP values from LightGBM's own `pred_contrib`, which matches the `shap`
library exactly on validation data, so the API image needs no `shap` or `numba`. One-hot and
missing-indicator columns are folded back into the field the applicant actually filled in.

![](reports/figures/shap_summary.png)

```json
{
  "request_id": "d4117364-113e-43c3-a35b-77fda1304d5b",
  "probability_of_default": 0.2053,
  "decision": "REVIEW",
  "reasons": [
    {"feature": "CREDIT_TERM", "impact": 0.3829},
    {"feature": "EXT_SOURCE_1 is missing", "impact": 0.1531},
    {"feature": "AMT_GOODS_PRICE", "impact": 0.1424}
  ],
  "model_version": "creditlens-serving:2"
}
```

`impact` is the contribution to the log-odds of default; only factors that push risk up are returned.

## Fairness

Audited with fairlearn on VAL half B ([`reports/metrics/fairness.csv`](reports/metrics/fairness.csv);
details in the [model card](MODEL_CARD.md)).

- **Gender was the #2 feature.** Dropping it cost 0.0007 AUC and raised the female/male approval
  ratio from 0.81 to **0.88**, so the serving model doesn't use it. A gap remains because men default
  more often in this data (9.9% vs 7.1%) and other fields correlate with gender.
- **Age fails the four-fifths rule:** under-25s are approved at 0.55× the rate of over-60s
  (48.6% vs 88.5%). Their default rate really is about twice as high (11.4% vs 5.5%), but that
  doesn't make the disparity acceptable by default. It is documented and flagged for review, not hidden.
- The model ranks less well for applicants over 60 (AUC 0.716) and under 25 (0.739).
- Limits: only gender and age can be audited, one at a time; there are no intersectional groups.

## Monitoring

`python -m creditlens.monitoring.drift` compares the API's prediction log (or a simulated batch)
with a TRAIN reference sample. It reports PSI per input and on the score, an Evidently
data-drift report, and the decision mix, and exits 1 if any input passes PSI 0.25.
A GitHub Actions job runs it weekly and uploads the report; a manual run opens an issue on a breach.

Simulated drift (income ×1.3, EXT_SOURCE_2 −0.1, 15% of applicants moved to unemployed or maternity leave):

| Feature | PSI | Status |
|---|---|---|
| EXT_SOURCE_2 | 1.497 | retrain |
| NAME_INCOME_TYPE | 1.306 | retrain |
| AMT_INCOME_TOTAL | 0.739 | retrain |
| ORGANIZATION_TYPE | 0.022 | stable |
| **PD score** | **0.045** | stable |

Approvals drop from 78.1% to 72.1%. Note that the **score barely moves while three inputs breach**:
higher income lowers PD, the other shifts raise it, and the new income types fall into the
encoder's "infrequent" bucket. Watching only the score would miss this.

![](reports/figures/drift_decision_mix.png)

**Label delay.** A default is only known months after the loan is made (the target is payment
difficulty on the first instalments). So AUC and calibration can only be checked on matured
cohorts, and in the meantime input PSI, score PSI and the decision mix are the early warnings.

## API usage

```bash
API_URL=https://creditlens-api-2stwmmnkxq-el.a.run.app
curl -s -X POST "$API_URL/predict" \
  -H "Content-Type: application/json" \
  -d @docs/example_request.json
```

| Endpoint | |
|---|---|
| `GET /health` | liveness |
| `GET /model-info` | version, threshold, review band, costs, test metrics, input schema |
| `POST /predict` | one application → PD, decision, top-3 reasons, model version |
| `POST /predict/batch` | up to 1,000 applications in one vectorised call |

Input is validated with pydantic: unknown fields are rejected, money must be positive,
`EXT_SOURCE_*` must be in [0, 1], and `DAYS_EMPLOYED` must be ≤ 0 or the dataset's 365243
"not employed" code. Optional fields may be omitted and are imputed as in training; unseen
category values are accepted and logged. Every response carries an `X-Request-ID` header. Logs
contain only request ID, latency, PD, decision and model version, never applicant data.

## Run it locally

```bash
make setup                      # deps, editable install, pre-commit hooks
make download                   # Kaggle CSVs -> data/raw (needs a Kaggle token + accepted rules)
make all                        # data -> features -> train -> tune -> calibrate -> threshold
                                #   -> explain -> fairness -> evaluate (TEST, once) -> export
make serve                      # API on :8080, docs at /docs
make ui                         # Streamlit on :8501
make mlflow-ui                  # MLflow on :5001
```

Or with Docker, after `make export` (or after downloading `model.joblib` from the
[`model-artifacts` release](https://github.com/puang59/CreditLens/releases/tag/model-artifacts)):

```bash
docker compose up               # api :8080, ui :8501, mlflow :5001
```

## Testing and CI

118 tests, 83% coverage (CI enforces ≥ 80%).

- **Unit tests:** SQL aggregates on hand-checked tables, feature engineering, the preprocessing
  pipeline, metrics and bootstrap CIs, threshold maths, PSI, reason-code folding, fairness metrics,
  and training/tuning/calibration on synthetic data with a throwaway MLflow store.
- **API contract tests:** valid and invalid payloads (422s), unknown fields, missing optional fields,
  unseen categories, batch limits, request-ID propagation, and a check that the request schema
  matches the model's inputs.
- **Model quality gate:** the exported model must reach ROC-AUC ≥ 0.75 on a 5,000-row labelled test
  holdout, and its mean PD must be within 1 point of the observed default rate.
- **Behavioural tests:** doubling income never raises PD for any applicant, better external scores
  don't raise risk, and row order doesn't change scores.
- **End-to-end drift run** on simulated data.

CI ([`ci.yml`](.github/workflows/ci.yml)) runs lint, the full suite and a Docker build on every push.
The model comes from a GitHub release. The labelled holdout can't be published (Kaggle's rules
forbid redistributing the data), so only its row IDs are committed and CI rebuilds it from Kaggle
with a token secret. A green run on `main` triggers [`deploy.yml`](.github/workflows/deploy.yml):
keyless auth via Workload Identity Federation, images to Artifact Registry, both services to
Cloud Run with `min-instances 0`, then a smoke test.

## Performance

| | |
|---|---|
| Single request, in-process | p50 9.6 ms |
| Locust, 20 users, 60 s, 1 worker | **124 req/s, p50 27 ms, p95 68 ms, p99 91 ms**, 0 failures |
| Same, 2 workers | 134 req/s, p95 35 ms |
| API image | 551 MB (mostly scipy, pandas, scikit-learn) |
| UI image | 732 MB |
| `model.joblib` | 3.1 MB |

The first run hit p95 130 ms. Profiling showed per-column pandas casts on 1-row frames; building
the frame with numpy brought a request from 11.7 to 9.6 ms of CPU, and with the GIL that's what
sets throughput. Measured on an M-series laptop with Locust on the same machine
([`latency.json`](reports/metrics/latency.json)).

## Limitations and future work

- **Feature store (e.g. Feast)** so the API can look up bureau and repayment history by applicant
  ID and serve the full model (+0.014 AUC).
- **Scheduled retraining** with Airflow or Prefect, triggered by the drift job.
- **Shadow and canary releases** with rollback via MLflow aliases (`champion` / `challenger`).
- **A WoE/IV logistic scorecard** as the regulator-friendly benchmark.
- **Label-delay-aware monitoring:** join matured outcomes back to predictions to track AUC and
  calibration by cohort.
- **Governance:** approval workflow, model inventory and periodic fairness review.
- **Persistent prediction log:** Cloud Run's filesystem is ephemeral, so production drift needs the
  log shipped to BigQuery or GCS.
- The serving model's PDs are slightly less well calibrated than the research model's, and age
  disparity needs a policy decision, not just a metric.

## Project structure

```
.
├── app/streamlit_app.py          # UI, built from /model-info
├── configs/                      # data, business costs, training (no magic numbers in src/)
├── docker/                       # API, UI and MLflow images
├── docs/example_request.json     # synthetic median applicant
├── load_tests/locustfile.py
├── notebooks/                    # 01 EDA, 03 model comparison
├── reports/{figures,metrics}/    # every number in this README comes from here
├── sql/                          # DuckDB aggregates
├── src/creditlens/
│   ├── data/                     # ingest, validate, split, evaluation samples
│   ├── features/                 # SQL features, engineering, preprocessing, stats
│   ├── models/                   # train, tune, calibrate, threshold, explain, fairness, eval, export
│   ├── api/                      # FastAPI app, schemas, predictor, JSON logging
│   └── monitoring/               # PSI, Evidently drift job
├── tests/                        # unit, API, quality gate, invariance, drift
├── .github/workflows/            # ci, deploy, weekly drift
├── MODEL_CARD.md
└── Makefile
```
