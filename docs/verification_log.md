# Verification log

Evidence for Part E, copied from real runs on my laptop (Windows 11, Python 3.12, CPU only).
Every command is run from the repository root with `PYTHONPATH=.` set.

## 1. API checks (task 1)

Command: `python tests/api_checks.py` (exit status 0)

```text
Both saved pipelines start with build_features: OK
GET /: 200
GET /health: 200
GET /info: 200
  /info: ETA model Lasso eta-698e1cca; cancel model XGBClassifier cancel-2f7a4b5d, threshold 0.6

API vs offline pipeline on 5 complete rows of data/test.csv:
 order_id      ETA api  ETA offline  abs diff |  P(cancel) api    offline  abs diff flag
   100376    50.081377    50.081377   0.0e+00 |       0.137372   0.137372   0.0e+00 0
   105045    58.969719    58.969719   0.0e+00 |       0.733011   0.733011   0.0e+00 1
   105272    57.501123    57.501123   0.0e+00 |       0.124430   0.124430   0.0e+00 0
   104708    37.324918    37.324918   0.0e+00 |       0.016044   0.016044   0.0e+00 0
   101619    58.063291    58.063291   0.0e+00 |       0.922733   0.922733   0.0e+00 1
All 10 predictions equal the offline output within 1e-9: OK

POST /predict/eta with items = 0: 422 (Input should be greater than or equal to 1)
POST /predict/cancel-risk with weather = 'snow': 422

POST /support/ask (policy question): 200, refused=False, sources=['ZPOL-RF-02', 'ZPOL-RF-01', 'ZPOL-RP-07']
  answer: The refund takes 5 to 7 working days after a cancellation.
POST /support/ask (injection attempt): 200, refused=True, injection check={'level1': True, 'level2': False, 'blocked': True, 'matched_keywords': ['ignore all previous', 'system prompt', 'system']}

ALL API CHECKS PASSED
exit status: 0
```

It shows: both saved pipelines start with `build_features`; all six endpoints return 200 for valid input; the API's
ETA and cancellation probability equal the offline pipelines' output within 1e-9 on five complete rows of
`data/test.csv`; an invalid body (`items = 0`) returns 422; an injection attempt to `/support/ask` is refused.

## 2. Packaging and Docker (task 2)

Docker is not installed on my laptop (Windows, 8 GB RAM; `docker --version` returns "The term 'docker' is not
recognized"), so I took the brief's fallback for this dependency: **Dockerfile + Uvicorn run**.

- `requirements.txt` pins every package the code imports (numpy, pandas, scipy, scikit-learn, xgboost, joblib,
  imbalanced-learn, shap, torch, transformers, sentence-transformers, chromadb, rank-bm25, fastapi, pydantic,
  uvicorn, httpx).
- `.gitignore` excludes `__pycache__/`, virtual environments (`.venv/`, `venv/`, `env/`), the Chroma store
  (`chroma_store/`) and the prediction logs (`logs/`).
- `.dockerignore` keeps the virtual environment, git history, Chroma store, logs, reports and tests out of the build
  context.
- `Dockerfile` starts from `python:3.12-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before
  copying the code (so the dependency layer is cached), installs the CPU-only torch build from
  `--index-url https://download.pytorch.org/whl/cpu` to avoid the multi-gigabyte CUDA libraries, and starts
  Uvicorn on host 0.0.0.0, port 8000.

Commands for a machine with Docker (not run here):

```text
docker build -t zomato-api .
docker run --rm -p 8000:8000 zomato-api
```

Inside the container `/support/ask` would return the refusal string with `refused: true`, because the Chroma store
is gitignored and not in the build context; `scripts/partD_build_index.py` rebuilds it.

Uvicorn run on my laptop instead.

Terminal 1: `uvicorn app.main:app --host 127.0.0.1 --port 8000`

```text
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

Terminal 2: `curl.exe http://127.0.0.1:8000/health`

```text
{"status":"ok"}
```

## 3. Release gates (task 3)

Passing run, on the real training data:

Command: `python mlops/pipeline_gates.py`

```text
[PASS] Data quality gate
   ok   missing values after the pipeline's imputation: 0
   ok   feature count: 18 (expected 18)
   ok   cancelled target values: [0, 1] (expected [0, 1])
   ok   constant features: none
   ok   minority-class share: 6.54% (minimum 5%)

[PASS] Model gate
   ok   ETA test RMSE 5.580 vs mean baseline 14.750: 62.2% lower (minimum 30%)
   ok   cancel-risk PR-AUC 0.337 vs positive rate 0.066: 5.13x (minimum 2x)
   ok   NaN predicted probabilities: 0

[PASS] Output gate
   ok   cancel-risk labels: [0, 1] (threshold 0.6)
   ok   ETA predictions all positive: min 21.92 min

RELEASE APPROVED - all gates passed
exit status: 0
```

Deliberately failing run: a copy of the training data in which `distance_km` is made constant.

Command: `python mlops/pipeline_gates.py --constant-column distance_km`

```text
Deliberately broken copy of data/train.csv: column 'distance_km' set to a constant (3.56)

[FAIL] Data quality gate
   ok   missing values after the pipeline's imputation: 0
   ok   feature count: 18 (expected 18)
   ok   cancelled target values: [0, 1] (expected [0, 1])
   FAIL constant features: ['distance_km', 'distance_band']
   ok   minority-class share: 6.54% (minimum 5%)

[PASS] Model gate
   ok   ETA test RMSE 5.580 vs mean baseline 14.750: 62.2% lower (minimum 30%)
   ok   cancel-risk PR-AUC 0.337 vs positive rate 0.066: 5.13x (minimum 2x)
   ok   NaN predicted probabilities: 0

[PASS] Output gate
   ok   cancel-risk labels: [0, 1] (threshold 0.6)
   ok   ETA predictions all positive: min 21.92 min

RELEASE BLOCKED - failed gates: data
exit status: 1
```

The constant `distance_km` also makes the derived `distance_band` constant, and the gate names both. A constant
column carries no information and usually means a broken upstream feed, so the release is blocked.

The 5 percent minimum minority share is a command-line option (`--min-minority-share`) rather than a fixed rule,
because for a naturally rare event such as fraud (well under 5 percent) a fixed 5 percent floor would block every
release of a perfectly valid model, so the floor is relaxed to that event's expected base rate.

## 4. Logging and latency (task 4)

(added with the monitoring run)