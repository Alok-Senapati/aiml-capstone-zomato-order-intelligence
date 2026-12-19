# Verification log

## API contract

```text
python -m tests.api_checks
API endpoints returned 200; five ETA and risk values match offline within 1e-9; invalid items returned 422; injection refused
exit 0
```

## Release gates

```text
python -m mlops.pipeline_gates
data quality: PASS
model: PASS
output: PASS
exit 0
```

```text
python -m mlops.pipeline_gates --demonstrate-failure
data quality: FAIL - eta constant feature: items; cancel constant feature: items
model: PASS
output: PASS
exit 1
```

The configurable minimum support is 5% here because rare cancellations need a lower threshold than more common events and still need enough examples to evaluate.

## Local request simulation

200 sequential TestClient prediction requests.

|   total_predictions |   total_errors |   flagged_share |   P50_ms |   P95_ms |   P99_ms |
|--------------------:|---------------:|----------------:|---------:|---------:|---------:|
|           200.00000 |        0.00000 |         0.19000 | 12.12135 | 18.62841 | 22.85432 |

ETA confidence is the training-validation share within 10 minutes. Risk confidence is the larger model score for cancellation or completion. Both are monitoring signals.

P99 captures slow responses that affect the experience of customers in the tail even when the average looks healthy.

```jsonl
{"timestamp": "2026-12-19T13:47:24.065134+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 49.41407337515758, "confidence": 0.9665621734587252, "latency_ms": 18.2378}
{"timestamp": "2026-12-19T13:47:24.081144+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.5824689865112305, "confidence": 0.5824689865112305, "latency_ms": 14.6312}
{"timestamp": "2026-12-19T13:47:24.097660+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 59.105579215859464, "confidence": 0.9665621734587252, "latency_ms": 14.7103}
{"timestamp": "2026-12-19T13:47:24.112661+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.042667850852012634, "confidence": 0.9573321491479874, "latency_ms": 13.8887}
{"timestamp": "2026-12-19T13:47:24.128658+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 58.624887470420255, "confidence": 0.9665621734587252, "latency_ms": 14.3062}
{"timestamp": "2026-12-19T13:47:24.211194+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.3781050443649292, "confidence": 0.6218949556350708, "latency_ms": 79.8908}
{"timestamp": "2026-12-19T13:47:24.241194+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 56.87790205806415, "confidence": 0.9665621734587252, "latency_ms": 26.361}
{"timestamp": "2026-12-19T13:47:24.262193+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.3306664228439331, "confidence": 0.6693335771560669, "latency_ms": 19.5197}
{"timestamp": "2026-12-19T13:47:24.284205+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 58.880322919450904, "confidence": 0.9665621734587252, "latency_ms": 19.6755}
{"timestamp": "2026-12-19T13:47:24.309724+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.1711271107196808, "confidence": 0.8288728892803192, "latency_ms": 22.8189}
{"timestamp": "2026-12-19T13:47:24.330722+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 58.90547040967479, "confidence": 0.9665621734587252, "latency_ms": 18.6141}
{"timestamp": "2026-12-19T13:47:24.354724+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.36181923747062683, "confidence": 0.6381807625293732, "latency_ms": 22.133}
{"timestamp": "2026-12-19T13:47:24.373722+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 43.48969384856938, "confidence": 0.9665621734587252, "latency_ms": 17.3457}
{"timestamp": "2026-12-19T13:47:24.393247+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.43262097239494324, "confidence": 0.5673790276050568, "latency_ms": 16.9619}
{"timestamp": "2026-12-19T13:47:24.412246+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 43.24373539297983, "confidence": 0.9665621734587252, "latency_ms": 17.6612}
{"timestamp": "2026-12-19T13:47:24.431247+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.2983095943927765, "confidence": 0.7016904056072235, "latency_ms": 17.3331}
{"timestamp": "2026-12-19T13:47:24.451247+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 60.92905306866129, "confidence": 0.9665621734587252, "latency_ms": 16.7311}
{"timestamp": "2026-12-19T13:47:24.472247+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.5624657273292542, "confidence": 0.5624657273292542, "latency_ms": 19.0019}
{"timestamp": "2026-12-19T13:47:24.490757+00:00", "endpoint": "/predict/eta", "model_version": "f1b87be1aef9", "prediction": 87.69018439132414, "confidence": 0.9665621734587252, "latency_ms": 17.0679}
{"timestamp": "2026-12-19T13:47:24.513764+00:00", "endpoint": "/predict/cancel-risk", "model_version": "d0e92d1c2605", "prediction": 0.18276479840278625, "confidence": 0.8172352015972137, "latency_ms": 20.7872}
```

## Drift results

| feature         |   bins |        KS |         p |     PSI | status   |
|:----------------|-------:|----------:|----------:|--------:|:---------|
| items           |      6 |   0.00805 |   0.99962 | 0.00074 | no drift |
| order_value_inr |     10 |   0.01327 |   0.88611 | 0.00168 | no drift |
| distance_km     |     10 |   0.01418 |   0.84707 | 0.00309 | no drift |
| prep_time_min   |     10 |   0.01436 |   0.83238 | 0.00297 | no drift |
| rider_load      |      5 |   0.00477 |   1.00000 | 0.00090 | no drift |
| promo_used      |      1 |   0.00805 |   0.99962 | 0.00000 | no drift |
| weather         |      4 | nan       | nan       | 0.00068 | no drift |

| feature         |   bins |        KS |         p |     PSI | status            |
|:----------------|-------:|----------:|----------:|--------:|:------------------|
| items           |      6 |   0.00805 |   0.99962 | 0.00074 | no drift          |
| order_value_inr |     10 |   0.01327 |   0.88611 | 0.00168 | no drift          |
| distance_km     |     10 |   0.61784 |   0.00000 | 4.89453 | significant drift |
| prep_time_min   |     10 |   0.01436 |   0.83238 | 0.00297 | no drift          |
| rider_load      |      5 |   0.00477 |   1.00000 | 0.00090 | no drift          |
| promo_used      |      1 |   0.00805 |   0.99962 | 0.00000 | no drift          |
| weather         |      4 | nan       | nan       | 0.23256 | significant drift |

## Container

The Docker CLI is unavailable on this workstation, so the image build could not be executed. The image excludes the local Chroma index and weight cache. Without those artifacts the assistant returns its refusal.

```text
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
GET /health
{"status":"ok"}
```

A simulated missing Chroma collection returned the exact documented support refusal.

## Isolated reproduction

The run used a separate copy of the repository sources and the existing Python 3.12 environment.
The copy started without generated data, reports, experiment records, model artifacts or a Chroma
collection. The source data and splits regenerated byte for byte.

```text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
python -m scripts.partA_clean_and_audit
Cleaned 11,960 rows. Wrote 9,568 train and 2,392 test rows.
python -m scripts.partB_eta
ETA rank 31/31; baseline 14.750; test RMSE 4.915; Lasso pipeline 3,434 bytes
python -m scripts.partB_cancel
Cancel XGBoost; AP 0.3386; threshold 0.60; manual metrics, root Gini and three SHAP additivity checks passed
python -m scripts.partB_neural
MLP 4609 parameters; 17 epochs; reloaded logits match; test AP 0.2890
python -m scripts.partC_customer_intelligence
Customer intelligence: six clustering fits, three anomaly methods and three recommendation lists
python -m scripts.partD_build_index
Indexed 18 policies; refund filter returned ZPOL-RF-01 at cosine similarity 0.5835
python -m scripts.partD_evaluate
Support selected reranked; threshold 0.30; 6 judge fallbacks
python -m scripts.partE_verify
Serving verification passed: API parity, gate success and failure, 200 requests and drift assertions
```

## Fresh GitHub clone

On 17 December 2026 IST, a fresh clone of `capstone/order-intelligence` at
`2ce736ab5075cd49201db8254ba38cd686be6b77` passed the reproduction commands above.
It reused the workstation's Python environment and local model weights, and rebuilt
the Chroma index. The reproduced ETA and cancellation pipelines, cancellation
threshold, support configuration and support answers matched their tracked
counterparts byte for byte.

```text
python -m ruff check .
All checks passed!
python -m ruff format --check .
27 files already formatted
```

## Day 20 submission reproduction

On 20 December 2026 IST, a fresh GitHub clone of public `main` at
`f126695900f7e90fc9584e58521fcb954ef4fd36` started with a clean working tree.
The run used the workstation's existing Python 3.12.13 environment and cached
language-model weights. It regenerated the data, trained the models, rebuilt the
Chroma index, and reran the support and serving evaluations.

```text
python data/generate_data.py
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
python -m scripts.partA_clean_and_audit
Cleaned 11,960 rows. Wrote 9,568 train and 2,392 test rows.
python -m scripts.partB_eta
ETA rank 31/31; baseline 14.750; test RMSE 4.915; Lasso pipeline 3,434 bytes
python -m scripts.partB_cancel
Cancel XGBoost; AP 0.3386; threshold 0.60; manual metrics, root Gini and three SHAP additivity checks passed
python -m scripts.partB_neural
MLP 4609 parameters; 17 epochs; reloaded logits match; test AP 0.2890
python -m scripts.partC_customer_intelligence
Customer intelligence: six clustering fits, three anomaly methods and three recommendation lists
python -m scripts.partD_build_index
Indexed 18 policies; refund filter returned ZPOL-RF-01 at cosine similarity 0.5835
python -m scripts.partD_evaluate
Support selected reranked; threshold 0.30; 6 judge fallbacks
python -m scripts.partE_verify
Serving verification passed: API parity, gate success and failure, 200 requests and drift assertions
python -m ruff check .
All checks passed!
python -m ruff format --check .
27 files already formatted
Training CSV SHA-256 matches every ETA experiment record
```

The training CSV, ETA experiment log, support answers, ETA and cancellation
pipelines, neural checkpoint, cancellation threshold, and support configuration
matched their tracked versions byte for byte. Only the verification log changed
in the clone as the serving run recorded new timings and request timestamps.
Human ratings were unavailable for the eight-answer Part D comparison.
