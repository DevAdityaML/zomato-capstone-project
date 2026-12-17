# Zomato Order Intelligence Platform

One reproducible repository that builds a food-delivery order-intelligence system end to end: a cleaned and audited
order dataset, a delivery-time (ETA) regression model, a cancellation-risk classifier with a neural-network challenger,
customer segmentation, anomaly detection and a restaurant recommender, a retrieval-augmented support assistant with
guardrails and an evaluation, and a served, tested, monitored API with release gates, drift checks and responsible-AI
documentation. All data is synthetic, produced by `data/generate_data.py` (seed 2026); no real Zomato data, policy or
system is involved.

| Part | What it builds | Script(s) | Report |
|---|---|---|---|
| A | Cleaning, statistical audit, 80/20 split | `partA_clean_and_audit.py` | `reports/partA_data_audit.md` |
| B | ETA regression; cancellation risk with cost threshold and SHAP; PyTorch challenger | `partB_eta_model.py`, `partB_cancel_risk.py`, `partB_neural_challenger.py` | `reports/partB_*.md` |
| C | K-Means segments, three anomaly detectors, item-based recommender | `partC_customer_intelligence.py` | `reports/partC_customer_intelligence.md` |
| D | Ticket triage, Chroma retrieval, grounded answers, guardrails, LLM judge | `partD_*.py` (5 scripts) | `reports/partD_support_assistant.md` |
| E | FastAPI service, packaging, release gates, monitoring, drift, responsible AI | `tests/api_checks.py`, `mlops/pipeline_gates.py`, `partE_*.py` (3 scripts) | `reports/partE_serving_and_responsible_ai.md`, `docs/` |

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py, the generated files, train/test splits (Part A), oos_questions.json and
              human_grades.json (Part D)
src/          importable modules: cleaning, features (build_features + pipelines), reporting, unsupervised, recommender
scripts/      one runnable script per Part / Stage: partA_*.py ... partE_*.py
reports/      one Markdown report per Part / Stage (7), plus neural_epochs.csv and drift_results.csv
experiments/  experiment_log.csv (Part B runs with data hash), Part D answers and judge scores
models/       eta_pipeline.joblib, cancel_pipeline.joblib, cancel_threshold.json, cancel_mlp.pt, rag_threshold.json
prompts/      triage_zero_shot.txt, triage_few_shot.txt, rag_answer.txt, judge_rubric.txt
app/          main.py (FastAPI), llm.py (local model or stub), triage, retrieval, assistant, judge
guardrails/   input_guard.py (injection + harmful content), output_guard.py (PII masking, link allow-list)
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model_card_eta.md, model_card_cancel_risk.md, decisions.md
ui/           app.py - optional Streamlit front end that calls the API (bonus, not part of the brief)
```

Not committed (see `.gitignore`): the virtual environment, `__pycache__/`, the Chroma store `chroma_store/` (rebuilt by
`scripts/partD_build_index.py`) and the prediction logs `logs/` (written by the API).

## Environment

- Python 3.12, CPU only, tested on Windows 11 and Linux. Create a virtual environment and install the pinned packages:

  ```
  python -m venv .venv
  .venv\Scripts\activate          (Windows)   |   source .venv/bin/activate   (Linux / macOS)
  pip install -r requirements.txt
  ```

- Every command below runs **from the repository root** with `PYTHONPATH=.` so that `src`, `app`, `guardrails` and
  `mlops` import:
  - Linux / macOS / Git Bash: prefix each command, e.g. `PYTHONPATH=. python scripts/partA_clean_and_audit.py`
  - Windows PowerShell: run `$env:PYTHONPATH="."` once per terminal, then `python scripts/partA_clean_and_audit.py`
- Part D downloads three models from Hugging Face on first use (about 1.2 GB, cached afterwards; no token needed).

## Reproduction commands (in order)

Each script overwrites its own outputs, so the committed reports and models are what these commands produce. The
right-hand column is the key line the command prints (values from my Windows laptop run).

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` (plus two more self-report lines) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11,960 \| train 9,568 \| test 2,392 \| report written to reports/partA_data_audit.md` |
| 3 | `PYTHONPATH=. python scripts/partB_eta_model.py` | `FINAL lasso test RMSE 5.580 vs baseline 14.750 (62.2% reduction; target 30%: MET)` |
| 4 | `PYTHONPATH=. python scripts/partB_cancel_risk.py` | `Cost-optimal threshold 0.60 (...). Test cost: about 5374 at 0.60 vs about 5525 at 0.50` |
| 5 | `PYTHONPATH=. python scripts/partB_neural_challenger.py` | `Epoch log saved to reports/neural_epochs.csv (17 epochs)` - early stop; the MLP does not beat Stage 2 |
| 6 | `PYTHONPATH=. python scripts/partC_customer_intelligence.py` | `Segmentation: ... chosen K=3`, then the anomaly table and `Report written to reports/partC_customer_intelligence.md` |
| 7 | `PYTHONPATH=. python scripts/partD_triage.py` | `few-shot  accuracy 0.81  invalid 0.00` (zero-shot 0.68; about 25 min on a laptop CPU) |
| 8 | `PYTHONPATH=. python scripts/partD_build_index.py` | `Index built: 18 documents in collection 'help_center' (chroma_store/), dim 384, cosine space ...` |
| 9 | `PYTHONPATH=. python scripts/partD_retrieval_eval.py` | summary table: hybrid + cross-encoder hit rate at 3 0.875, MRR 0.8631 (best) |
| 10 | `PYTHONPATH=. python scripts/partD_answers_guardrails.py` | `Answered 16/16 golden; refused 6/8 out-of-scope` and the injection precision/recall table |
| 11 | `PYTHONPATH=. python scripts/partD_evaluation.py` | `Human vs judge: MAD 1.50, within one point 50%` (reuses the committed judge cache and my grades) |
| 12 | `PYTHONPATH=. python tests/api_checks.py` | `ALL API CHECKS PASSED` (exit status 0) |
| 13 | `PYTHONPATH=. python mlops/pipeline_gates.py` | `RELEASE APPROVED - all gates passed` (exit 0); add `--constant-column distance_km` for `RELEASE BLOCKED - failed gates: data` (exit 1) |
| 14 | `PYTHONPATH=. python scripts/partE_monitor.py` | `200 requests sent: 190 answered 200, 10 rejected 422; 190 lines in logs/predictions.jsonl` |
| 15 | `PYTHONPATH=. python scripts/partE_drift.py` | shifted copy: `distance_km` PSI 4.89 and `weather` PSI 0.23, both `significant drift`; saves `reports/drift_results.csv` |
| 16 | `PYTHONPATH=. python scripts/partE_responsible_ai.py` | `Privacy table: 38 columns/keys in 8 files; ...` then the oversight-band table |

Commands 3 to 16 can start from the committed data; command 9 needs the store built by command 8.

## Free-path choices

| Choice | What I used | Why |
|---|---|---|
| Language model | **Local** `Qwen/Qwen2.5-0.5B-Instruct` via `transformers`, greedy decoding (`ZOMATO_LLM=local`, the default) | Free, no API key, no customer text leaves the machine |
| Stub fallback | `ZOMATO_LLM=stub` runs every Part D script without the language model (keyword triage, top-policy answers, regex injection check, overlap judge); the small embedding and reranker models are still used | Works on a machine that cannot download or run the language model |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions, normalised) | Small, CPU-friendly, good general retrieval quality |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Best mean reciprocal rank in the Part D comparison |
| Vector store | ChromaDB, persistent, cosine space, in `chroma_store/` (gitignored) | Local, no server |
| Docker | **Not used on my laptop** (Docker not installed): the brief's fallback "Dockerfile + Uvicorn run" | The `Dockerfile` is in the repo; the Uvicorn run and `/health` answer are in `docs/verification_log.md` |

## How a new engineer runs the API

```
pip install -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py        # once, so /support/ask can retrieve (models/ are committed)
PYTHONPATH=. uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Then open `http://127.0.0.1:8000/docs` for the interactive documentation, or call it:

```
curl http://127.0.0.1:8000/health                       # {"status":"ok"}  (PowerShell: curl.exe ...)
curl -X POST http://127.0.0.1:8000/predict/eta -H "Content-Type: application/json" -d "{\"restaurant_id\": 61, \"order_ts\": \"2026-01-22 19:30:00\", \"city\": \"Mumbai\", \"items\": 3, \"order_value_inr\": 566, \"distance_km\": 3.6, \"rider_load\": 1, \"weather\": \"clear\", \"payment_mode\": \"upi\", \"promo_used\": 0}"
```

Endpoints: `GET /`, `GET /health`, `GET /info` (model names, versions, threshold, features), `POST /predict/eta`,
`POST /predict/cancel-risk` (probability, flag at the saved threshold), `POST /support/ask` (answer, refused flag,
sources, guardrail decisions). Invalid bodies return 422. Each prediction writes one line to `logs/predictions.jsonl`.

With Docker: `docker build -t zomato-api .` then `docker run --rm -p 8000:8000 zomato-api` (the Chroma store is not
in the image, so `/support/ask` refuses there until the index is built inside the container).

**Optional UI (bonus):** with the API running, in a second terminal run `streamlit run ui/app.py` and open
`http://localhost:8501` - three tabs (ETA, cancellation risk with its oversight band, support assistant), all served
by the API. It runs locally only.

## Verification notes

- **Exact numbers can differ slightly between machines.** XGBoost and PyTorch use CPU-specific floating-point paths;
  on my Windows laptop Stage 2 chose XGBoost with threshold 0.60, while a Linux run chose logistic regression (the
  two were a near-tie by cross-validated PR-AUC). Every later script reads the saved model and threshold from
  `models/`, so nothing downstream is hard-coded.
- **The language model is slow on a CPU** (triage about 25 minutes, answers and guardrails about 5 minutes, each
  assistant call several seconds) and its judge scores vary between machines. Re-running
  `partD_answers_guardrails.py` can change some answers; the judge cache is then rebuilt automatically, and my
  human grades in `data/human_grades.json` refer to the committed answers.
- The Hugging Face warning about an unauthenticated request is harmless: no token is used or needed.
- Full evidence for Part E (API checks, Uvicorn run, gates, monitoring with 20 log lines) is in
  `docs/verification_log.md`.

## Security note

No API keys, tokens or passwords are stored in this repository or needed to run it. Models are downloaded only from
the official Hugging Face repositories named above, and the saved models in `models/` were produced by the scripts in
this repository; never load model files (pickle/joblib) from an untrusted source, because loading them can run code.
The prediction logs hold no request bodies or identifiers.

## Data dictionary

### orders.csv (raw, deliberately dirty; 12,400 rows)

| Column | Type (after cleaning) | Meaning |
|---|---|---|
| order_id | integer | Order identifier (12,000 unique values; 400 rows are exact duplicates) |
| customer_id | integer | Joins to `customers.csv` |
| restaurant_id | integer | Joins to `restaurants.csv` |
| order_ts | datetime | Order time; raw text in two formats, `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city | text | Bengaluru, Mumbai, Delhi, Hyderabad or Pune; raw has mixed case, stray spaces and the spelling "Bangalore" |
| items | integer | Number of items in the basket (raw has 25 impossible zeros) |
| order_value_inr | float | Basket value in Indian Rupees; some raw rows are text such as `INR 1,240` |
| distance_km | float | Restaurant-to-customer distance in km (raw has missing values and 15 negative values) |
| prep_time_min | float | Kitchen preparation time in minutes (has missing values) |
| rider_load | float | Orders already assigned to the rider (has missing values) |
| weather | text | clear, rain or heavy_rain; raw stores some missing values as the text `NA` |
| payment_mode | text | upi, card, cod (cash on delivery) or wallet |
| promo_used | 0/1 | Whether a promo code was applied |
| delivery_time_min | float | Delivery time in minutes; target of Part B Stage 1 (ETA) |
| cancelled | 0/1 | Whether the order was cancelled; target of Part B Stage 2 (about 6.5% positive) |
| refund_issued | 0/1 | Whether a refund was issued; recorded after the order outcome, so it leaks the target |

### Other files

| File | Contents |
|---|---|
| restaurants.csv | 240 restaurants: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | 1,800 customers: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (used in Part C) |
| interactions.csv | 19,694 ratings (user_id, restaurant_id, rating 1 to 5) from a separate panel; user_id is not customer_id |
| tickets.csv | 600 support tickets: ticket_id, text, category (six categories) |
| help_center.json | 18 policy documents: doc_id, text |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket; used only to score Part C detectors |
| train.csv / test.csv | Part A 80/20 split of the cleaned orders (stratified on cancelled, seed 42) with `is_value_outlier`; missing values kept |
| train_imputed.csv / test_imputed.csv | Same split with missing values filled using training-set medians and mode |