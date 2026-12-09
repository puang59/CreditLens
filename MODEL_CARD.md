# Model card: CreditLens serving model

Follows the structure of *Model Cards for Model Reporting* (Mitchell et al., 2019).
Every number below comes from a file in `reports/metrics/` or `artifacts/`.

## Model details

| | |
|---|---|
| Name / version | `creditlens-serving` v2 in the MLflow registry (`metadata.json` → `model_version`) |
| Research model | `creditlens-lgbm` v1, alias `champion` (full feature set incl. credit history) |
| Type | LightGBM gradient-boosted trees (binary log-loss), monotone-constrained, in one sklearn `Pipeline` with feature engineering and preprocessing |
| Output | Probability of default (PD), an APPROVE / REVIEW / REJECT decision, the top 3 reason codes |
| Trained | 2026-12-09, from git commit recorded in `artifacts/metadata.json` |
| Owner | _TODO: name / team_ |
| License | MIT (code). The training data is subject to the Kaggle competition rules. |

## Intended use

A portfolio demonstration of an end-to-end credit-risk ML system: estimate the probability that an
applicant for an unsecured consumer loan will have payment difficulties, and turn it into a
cost-aware recommendation that a human underwriter reviews.

## Out-of-scope uses

- **Not for real credit decisions.** It is trained on a public competition dataset (Home Credit,
  2018) from one lender's portfolio, with anonymised and partly obfuscated features. It has not
  been validated, approved or governed for any real lending.
- Not for any population other than Home Credit's applicants of that period, and not for other
  products (mortgages, business loans).
- Not as a sole decision-maker: REVIEW cases are meant for a person, and the reason codes are
  model explanations, not adverse-action notices.

## Training data

- Kaggle *Home Credit Default Risk*: `application_train` (307,511 applicants, 8.07% defaults),
  plus `bureau`, `previous_application` and `installments_payments` for the research model.
- 4 rows with `CODE_GENDER = XNA` were removed. The rest was split once, stratified 70 / 15 / 15
  (seed 42): TRAIN 215,254 · VAL 46,126 · TEST 46,127, each at 8.07% default rate.
- VAL is split again 50/50: half A for calibration candidates, half B for choosing the
  calibrator and the decision threshold.
- The serving model uses only **30 application-form fields** that a caller can actually send
  (the top raw inputs by mean |SHAP|, `CODE_GENDER` excluded).

## Evaluation data

The locked TEST split (46,127 applicants), scored once per model. Confidence intervals are
1,000-sample bootstrap 95% intervals.

## Metrics

| Model (TEST) | ROC-AUC | PR-AUC | KS | Brier |
|---|---|---|---|---|
| Research model, all features | **0.785** [0.777, 0.792] | 0.285 [0.272, 0.300] | 0.430 [0.416, 0.446] | 0.0658 |
| **Serving model, 30 fields** | **0.771** [0.764, 0.778] | 0.264 [0.252, 0.278] | 0.408 [0.396, 0.425] | 0.0669 |

Baseline for context: predicting the base rate for everyone gives ROC-AUC 0.5 and Brier 0.074.
Accuracy is not reported: approving everyone is 91.9% accurate and catches no defaulters.

## Decision threshold and cost assumptions

- A missed defaulter (false negative) is assumed to cost **5×** a wrongly declined good applicant
  (false positive) (`configs/business.yaml`). These are illustrative, not a real lender's numbers.
- The cutoff minimising expected cost on VAL half B is **t\* = 0.16** for the serving model
  (0.14 for the research model; the theoretical value for perfectly calibrated scores is 1/6).
- PD < 0.11 → APPROVE, 0.11–0.21 → REVIEW, > 0.21 → REJECT.
- On TEST (research model) the cost-based cutoff lowers expected cost by **17%** vs t = 0.5,
  which would approve 99.4% of applicants and catch only 4% of defaults.
- Sensitivity: t\* moves to 0.35 at a 2:1 cost ratio and 0.10 at 10:1 (`threshold_sensitivity.csv`).

## Calibration

The raw LightGBM probabilities are already well calibrated (mean PD 7.98% vs 8.07% observed,
reliability curve on the diagonal). Isotonic and sigmoid calibration were fit on VAL half A and
compared on half B; isotonic made Brier and PR-AUC slightly *worse* and sigmoid was neutral, so the
raw probabilities are served. The comparison re-runs automatically with every retrain.

## Behavioural constraints

Monotone constraints guarantee that, all else equal, PD never rises with higher income or higher
external scores, and never falls with a higher credit-to-income or annuity-to-income ratio. The
unconstrained model learned an inverted U in income and raised PD for 58% of applicants when their
income doubled. The constraint costs 0.0009 AUC on VAL half B (0.0011 on TEST).

## Fairness analysis

Measured with fairlearn on VAL half B, for the research model and for the same model retrained
without `CODE_GENDER` (the ablation behind the serving model's feature choice). "Approved" means
PD below the review band.

| Group | Approval rate | TPR (defaulters caught) | AUC |
|---|---|---|---|
| Women | 77.3% → 75.7% | 0.44 → 0.44 | 0.780 |
| Men | 62.7% → 66.3% | 0.58 → 0.55 | 0.776 |

(→ shows the effect of removing `CODE_GENDER`.)

- **Gender**: `CODE_GENDER` was the #2 feature by mean |SHAP|. Removing it costs 0.0007 AUC and
  raises the female/male approval ratio from 0.81 to 0.88, so the serving model does not use it.
  A gap remains because men in this data default more often (9.9% vs 7.1%) and other features
  correlate with gender.
- **Age**: applicants under 25 are approved at 0.55× the rate of the most-approved age group
  (48.6% vs 88.5% for 60+). This mostly tracks a real difference in default rates (11.4% vs 5.5%),
  but it fails the four-fifths rule. Age stays in the model and is **flagged**, not hidden: a real
  deployment would need a legal review (e.g. ECOA allows age only in empirically derived,
  demonstrably sound systems, and not to the detriment of older applicants).
- The model's AUC is lower for applicants aged 60+ (0.716) and under 25 (0.739), so its
  rankings are less reliable for them.
- Limitations: groups are measured one at a time (no intersections), and only gender and age
  are available; other protected attributes cannot be audited from this data.

## Explainability

Each prediction carries its top 3 risk-raising factors, computed with exact TreeSHAP
(LightGBM `pred_contrib`, identical to the `shap` library on VAL, max difference 0.0). One-hot and
missing-value indicators are folded back into the original field, so a reason reads
`EXT_SOURCE_1 is missing` or `NAME_FAMILY_STATUS=Separated`. The values explain the model's log-odds,
which is what the decision is based on.

## Limitations

- The serving model drops credit-bureau and repayment history (−0.014 AUC vs the research model)
  because the API has no feature store to fetch it by applicant ID.
- The training data is from one lender, one country and one period. Performance will degrade as
  the applicant mix or economy changes.
- External scores (`EXT_SOURCE_*`) are opaque third-party scores; their meaning and fairness
  properties are unknown.
- Costs are assumptions. A real lender would derive them from loss-given-default and margin data.

## Ethical considerations

Credit models decide access to money, and errors fall unevenly. This model is a demonstration, uses
an anonymised public dataset, logs no applicant data in the API (only request ID, latency, PD,
decision and model version), and routes borderline cases to a human. It should not be used to make
or justify decisions about real people.

## Monitoring plan

- **Inputs**: PSI per field against the TRAIN reference sample (0.1 monitor, 0.25 retrain review),
  and an Evidently data-drift report. A scheduled GitHub Actions job runs weekly.
- **Score and decisions**: PSI on the PD distribution and the APPROVE / REVIEW / REJECT mix.
- **Performance**: default labels arrive months after the decision, so AUC and calibration can only
  be measured on matured cohorts. Until then, input, score and decision-mix drift are the early
  warning signals. A simulated shift shows why both are needed: three inputs breach PSI 0.25 while
  score PSI stays at 0.045.
- **Release gate**: CI fails if the exported model's holdout AUC drops below 0.75 or any behavioural
  test (monotonicity, invariance) fails.
