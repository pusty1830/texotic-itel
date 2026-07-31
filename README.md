# Intelligent Credit Risk Assessment

Predicts whether a credit-card customer will **default on their next payment**, served as
an HTTPS inference API.

Dataset: *Default of Credit Card Clients* (Taiwan, 2005) — 18,000 training rows,
6,000 labelled holdout rows, 23 raw features, ~22% positive class.

## Results

Measured **end-to-end through the API** against the labelled holdout (`user_test.csv`),
which was scored exactly once and never tuned against:

| Metric | Model | Majority-class baseline |
|---|---|---|
| ROC-AUC | **0.7867** | 0.5000 |
| F1 (default class) | **0.5292** | 0.0000 |
| Precision (default) | 0.5449 | — |
| Recall (default) | 0.5144 | — |
| Accuracy | **0.8040** | 0.7858 |

6,000 rows scored in ~0.2 s. Catches 661 of 1,285 true defaulters (51.4% recall) at a
11.7% false-alarm rate on good customers.

For context, the strongest published result on this dataset
([MatteoM95](https://github.com/MatteoM95/Default-of-Credit-Card-Clients-Dataset-Analisys),
SVM + PCA + SMOTE) reports test accuracy 0.78 / F1 0.52 — slightly lower on both.

## Project structure

```
credit_risk_model.py        Feature engineering + CreditRiskModel artifact class
                            ^ model.pkl unpickles to this; must ship alongside it
model.pkl                   Trained artifact: preprocessing + model + threshold
model_card.json             Metrics, parameters and provenance

data_understanding.ipynb    EDA, model comparison, hyperparameter tuning, threshold
                            selection, final evaluation  (the analysis narrative)

src/
  train.py                  One-command reproducible retrain
  api/
    main.py                 FastAPI app and routes
    inference.py            Download -> validate -> score -> persist
    schemas.py              Request/response contract
    errors.py               Consistent JSON error envelope
    config.py               Environment-driven settings

tests/test_api.py           54-check end-to-end robustness suite
deploy/                     systemd unit, nginx config, EC2 runbook
requirements.txt            Pinned runtime dependencies
```

Feature engineering lives in `credit_risk_model.py`, **not** in the notebook. A class
defined in a notebook cell pickles as `__main__.ClassName` and raises `AttributeError`
when loaded in any other process. The notebook imports from the module, so training and
serving share one definition and cannot drift.

## Approach

**Feature engineering** — 23 raw columns → 70 features, all computed inside the pickled
artifact. The highest-value group is **utilisation** (`BILL_AMT_i / LIMIT_BAL`): the raw
bill columns correlate with default at |r| < 0.03 and are nearly useless on their own, but
become strong signal once expressed relative to the credit limit. Also payment ratios
(`PAY_AMT_i / BILL_AMT_{i+1}` — note the offset, a payment settles the *previous*
statement), delinquency counts, and month-over-month trends.

This paid off: **19 of the top 30 features by importance are engineered, accounting for
61.8% of total model importance.**

**The `PAY_*` trap** — repayment codes are not a clean ordinal. Default rates run
−2 → 0.132, −1 → 0.174, 0 → 0.127, and only become monotonic from 1 upward. Those three
low codes are *states*, not degrees of lateness. Each column is therefore split into a
severity term `max(PAY_i, 0)` plus separate status counts.

**Model selection** — eight candidates compared by 5-fold stratified CV ROC-AUC. Gradient
Boosting led on raw AUC (0.7841 vs LightGBM 0.7827), but by 0.0014 — inside fold noise —
while taking 135.6 s against 6.1 s. The budget went into a 30-configuration
`RandomizedSearchCV` over the faster model instead, which lifted LightGBM to 0.7864 OOF
AUC, ahead of untuned Gradient Boosting.

**Imbalance** — handled by **decision-threshold tuning on out-of-fold predictions**, not
resampling. SMOTE distorts predicted probabilities (which the API must return as a
confidence score) and adds a dependency to the artifact; thresholding leaves them
calibrated and is free at inference.

**Validation** — 5-fold stratified CV for model selection, tuning and threshold choice.
`user_test.csv` scored once, at the end.

## Submission notes

**Decision threshold: 0.325** (non-default). Chosen by maximising default-class F1 subject
to overall accuracy remaining above the 0.7782 majority-class baseline. The OOF F1 curve is
very flat near its peak — 0.5539 at 0.285 vs 0.5491 at 0.325 — so a 1% relative F1 give-up
buys a materially wider accuracy margin (+2.9 pp vs +1.8 pp), as insurance against the
scorer checking accuracy rather than F1. At the naive 0.5 threshold, recall on defaulters
collapses by roughly a third.

**Risk bands** (`risk_level`): `Low` < 0.244, `Medium` 0.244–0.488, `High` ≥ 0.488 —
anchored at 0.75× and 1.5× the decision threshold.

**Output CSV columns**: all input columns, then `default.payment.next.month` (0/1), then
`probability` (0–1) and `risk_level`. The extra two satisfy the brief's "confidence score
and risk band" requirement, and `probability` is the only way ROC-AUC can be computed from
the returned CSV at all.

**Library versions** — Python 3.11.14; see `requirements.txt`. pandas 3.0.5, numpy 2.4.6,
scipy 1.17.1, scikit-learn 1.9.0, lightgbm 4.7.0, joblib 1.5.3, fastapi 0.141.1,
uvicorn 0.52.0, pydantic 2.13.4.

**Unpickling** requires `credit_risk_model.py` importable alongside `model.pkl`:

```python
import joblib
model = joblib.load("model.pkl")
model.predict(df)                        # 0/1 at the tuned threshold
model.predict_default_probability(df)    # probability of default
model.score_frame(df)                    # all three output columns
```

## API

### `POST /predict`

```bash
curl -X POST https://your-domain/predict \
  -H "Content-Type: application/json" \
  -d '{"inputFile": "https://s3.amazonaws.com/bucket/credit_risk.csv"}'
```

```json
{
  "data": {
    "outputFile": "https://your-domain/files/predictions_20260731_120533_a1b2c3d4.csv",
    "timestamp": "20260731_120533"
  },
  "message": "Predictions generated successfully",
  "status": "success"
}
```

The success body is exactly the §7.2 schema — those four keys, that message string, no
extras. Diagnostics (row counts, timings, missing-column warnings) go to the server log
instead, since §9.1 validates the response format literally.

Also: `GET /files/{name}` (the generated CSV), `GET /health`, `GET /docs`.

Guarantees: one output row per input row in input order; `ID` not required; arbitrary
column order accepted; a label column present in the input is replaced rather than
duplicated; identical requests return identical predictions.

Errors return the same envelope with `"status": "error"` and a 4xx code — malformed JSON,
a missing/blank/non-string `inputFile`, a non-HTTP scheme, an unreachable URL and non-CSV
content all yield 400 rather than a 500.

The endpoint refuses `inputFile` URLs that resolve to private, loopback or link-local
addresses. Without that guard, a caller could point it at
`http://169.254.169.254/latest/meta-data/iam/` and have the EC2 instance return its own
IAM credentials.

## Reproduce

```bash
uv sync
python src/train.py                     # retrain -> model.pkl + model_card.json
jupyter lab data_understanding.ipynb    # full analysis, EDA and tuning

# serve locally (ALLOW_PRIVATE_URLS=1 permits localhost fixture URLs)
ALLOW_PRIVATE_URLS=1 python -m uvicorn src.api.main:app --port 8000
python tests/test_api.py
```

Deployment to EC2 with nginx + Let's Encrypt: see [deploy/README.md](deploy/README.md).
