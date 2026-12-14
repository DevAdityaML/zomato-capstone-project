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

(added with the Dockerfile)

## 3. Release gates (task 3)

(added with mlops/pipeline_gates.py)

## 4. Logging and latency (task 4)

(added with the monitoring run)