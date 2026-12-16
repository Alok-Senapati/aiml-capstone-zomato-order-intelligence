# Zomato Order Intelligence

This capstone uses synthetic orders to estimate delivery time, flag cancellation risk and answer questions about a fictional help centre. The same held-out orders support the predictive evaluations and serving checks. Customer segmentation, basket anomaly detection and restaurant ranking are batch analyses.

## Reproduce locally

Use Python 3.12. Run from the repository root. In PowerShell, activate the virtual environment with `.venv\Scripts\Activate.ps1` and set `$env:PYTHONPATH = "."`. The commands below use Bash activation. The pinned requirements install CPU PyTorch. The existing Windows uv configuration specifies a CUDA wheel and was used for the working environment, with workloads run on the CPU.

```bash
python -m venv .venv
source .venv/bin/activate
export PYTHONPATH=.
python -m pip install -r requirements.txt
```

The support evaluation uses Qwen2.5-0.5B-Instruct with greedy decoding, all-MiniLM-L6-v2 embeddings and an MS MARCO MiniLM cross-encoder. Download the public model weights once before building the index. The code uses local copies after that. Chroma persists the cosine collection in the ignored `chroma_store/` directory.

```bash
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-0.5B-Instruct', local_dir='hf_cache/qwen'); snapshot_download('sentence-transformers/all-MiniLM-L6-v2', local_dir='hf_cache/encoder', allow_patterns=['*.json', '*.txt', 'model.safetensors']); snapshot_download('cross-encoder/ms-marco-MiniLM-L6-v2', local_dir='hf_cache/reranker', allow_patterns=['*.json', '*.txt', 'model.safetensors'])"
```

If a machine cannot load Qwen, set `SUPPORT_STUB=1` for deterministic ticket routing, extractive policy responses and overlap judging. If the sentence encoder is unavailable, set `SUPPORT_TFIDF=1` and rebuild the index. If the cross-encoder is unavailable, the reranked row equals hybrid. A changed backend requires rerunning the evaluation to rebuild its threshold settings.

| Run in order | Expected result |
|---|---|
| `python data/generate_data.py` | Writes the eight raw data files with generator seed 2026. |
| `python -m scripts.partA_clean_and_audit` | Cleans 11,960 orders and saves 9,568 train and 2,392 test rows. |
| `python -m scripts.partB_eta` | Design rank 31/31. Lasso test RMSE is 4.915 minutes versus a 14.750-minute baseline. |
| `python -m scripts.partB_cancel` | XGBoost AP 0.3386, threshold 0.60, and manual metric and SHAP checks pass. |
| `python -m scripts.partB_neural` | 4,609 parameters, 17 epochs, reloaded logits match, and test AP is 0.2890. |
| `python -m scripts.partC_customer_intelligence` | Writes clustering, anomaly and recommendation results. |
| `python -m scripts.partD_build_index` | Indexes 18 policies and prints the refund metadata query result. |
| `python -m scripts.partD_evaluate` | Selects the reranked retriever at a 0.30 cosine cutoff. |
| `python -m tests.api_checks` | Checks five paired predictions, input validation and injection refusal. |
| `python -m mlops.pipeline_gates` | Prints a pass for data quality, model performance and output checks. |
| `python -m mlops.pipeline_gates --demonstrate-failure` | Names the constant feature and exits 1. |
| `python -m scripts.partE_verify` | Writes release evidence and responsible AI reports from 200 simulated requests and drift checks. |
| `python -m ruff check .` | Checks maintained Python code. |
| `python -m ruff format --check .` | Checks Python formatting. |

For the independent accuracy review, read cases 1 through 8 in `experiments/support_answers.csv`
and rate the responses against the supplied policies on the five-point accuracy scale.
Pass the eight scores in case order to `python -m scripts.partD_review` to calculate agreement.

## Service

Start the API with `python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Request `GET /health` for a health check and `GET /info` for model versions and fields. To send a prediction, POST a JSON order to `/predict/eta` or `/predict/cancel-risk`. Send `{"question":"What does ZPOL-GC-04 say?"}` to `/support/ask`. FastAPI's `/docs` shows the request schemas. The container starts the same service and can serve the saved prediction pipelines. The local policy index and model downloads are needed for support answers.

| Path | Contents |
|---|---|
| `data/` | Generator, source data, clean and imputed splits, and out-of-scope questions |
| `src/`, `scripts/` | Reusable preprocessing, modelling code and reproduction entry points |
| `models/`, `experiments/` | Fitted models, thresholds and ETA search results |
| `app/`, `guardrails/`, `prompts/` | Inference, assistant and validation rules |
| `mlops/`, `tests/` | Release gates, monitoring, drift and API checks |
| `reports/`, `docs/` | Evaluations, decision records, model cards and verification evidence |

## Code conventions

Module docstrings state where each file fits in the workflow. Public functions use
Google-style docstrings with parameter types, units and return values where
applicable. Inline comments explain decisions such as fitting preprocessing on
training data, selecting thresholds out of fold, and validating offline and API
predictions against the same test orders.

Use `src` for logic shared by training and serving. The `app` package owns HTTP
and support inference, `guardrails` owns support input and output checks, and
`mlops` owns release checks and telemetry. The modules in `scripts` coordinate
reproduction and write reports. The modules in `tests` check the public API
against the saved artifacts.

## Order fields

| Field | Meaning |
|---|---|
| `order_id` | Synthetic order identifier |
| `customer_id` | Key into the synthetic customer table |
| `restaurant_id` | Key into the restaurant catalog |
| `order_ts` | Local ordering timestamp in one of two source formats |
| `city` | One of five cities, with deliberate case and spelling variation |
| `items` | Number of items ordered |
| `order_value_inr` | Basket value in INR, sometimes encoded with a prefix and separators |
| `distance_km` | Restaurant-to-customer distance in kilometres |
| `prep_time_min` | Kitchen preparation estimate in minutes |
| `rider_load` | Order-time dispatch queue snapshot |
| `weather` | Clear, rain or heavy rain, with missing values encoded as text |
| `payment_mode` | UPI, card, cash on delivery or wallet |
| `promo_used` | Promotion indicator |
| `delivery_time_min` | Observed delivery duration and ETA target |
| `cancelled` | Binary cancellation target |
| `refund_issued` | Post-order refund indicator, deliberately included as a leakage trap |

- `restaurants.csv` contains synthetic cuisine, rating, average prep time and price tier.
- `customers.csv` contains city and four behavioural measures.
- `anomaly_truth.csv` contains the injected abnormal basket IDs.
- `interactions.csv` is a separate sparse ratings panel whose users have a separate ID namespace.
- `tickets.csv` contains synthetic support messages and their categories.
- `help_center.json` contains the fictional policies and their identifiers.
- `golden_set.json` maps questions to relevant policy IDs.
