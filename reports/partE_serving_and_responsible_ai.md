# Part E - Serving, MLOps, monitoring and responsible AI

<!-- section:serving -->

## Serving, packaging and release gates (tasks 1-3)

`app/main.py` is a FastAPI service with GET /, /health, /info and POST /predict/eta, /predict/cancel-risk, /support/ask. Pydantic models validate every body (for example items at least 1, weather one of clear, rain, heavy_rain). Both saved pipelines are loaded once at start-up and start with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, so serving runs the training feature code with the training-set restaurant counts frozen inside the pipeline, which rules out training-serving skew. `/support/ask` runs the Part D chain: content policy, two-level injection check, retrieval, similarity threshold and output guard.

`tests/api_checks.py` (exit status 0) shows the API's ETA and cancel probability equal the offline pipelines' output within 1e-9 on five complete test rows, a 422 for items = 0 and a refused injection. Packaging: pinned `requirements.txt`, `.gitignore`, `.dockerignore` and a slim `Dockerfile` (CPU-only torch, Uvicorn on 0.0.0.0:8000); Docker was not available on the laptop, so the API was run with Uvicorn and /health answered `{"status": "ok"}`. `mlops/pipeline_gates.py` passed on the real data (exit 0) and blocked a copy with a constant `distance_km` (exit 1). All evidence is in `docs/verification_log.md`.
<!-- end:serving -->

<!-- section:monitoring -->

## Structured logging and metrics (task 4)

Every prediction request writes one JSON line to `logs/predictions.jsonl` (gitignored) with exactly six fields - timestamp, model_version, endpoint, prediction, confidence, latency_ms - and never the request body, identifiers, free text or keys. Confidence: for ETA it falls with distance (1 - distance/40, floor 0.5), for cancel risk it is max(p, 1 - p), for the assistant the top retrieval similarity. `mlops/monitoring.py` keeps a counter (total predictions, total errors), a gauge (flagged share of the last 100 cancel-risk predictions) and the latency distribution.

`scripts/partE_monitor.py` sent 200 simulated requests through the test client (seed 42, shuffled): 100 ETA, 80 cancel-risk, 10 support questions (policy, out-of-scope and injection) and 10 invalid bodies, after one unlogged warm-up call that loads the language and embedding models, so the table shows steady-state serving.

| endpoint | requests | P50 ms | P95 ms | P99 ms | mean ms |
|---|---|---|---|---|---|
| all 190 logged predictions | 190 | 22.00 | 1,023.05 | 7,369.43 | 366.61 |
| /predict/cancel-risk | 80 | 22.58 | 36.63 | 720.65 | 58.88 |
| /predict/eta | 100 | 21.31 | 65.13 | 103.90 | 28.14 |
| /support/ask | 10 | 6,230.03 | 11,878.19 | 13,816.80 | 6,213.09 |

| metric | value |
|---|---|
| total predictions (counter) | 190 |
| total errors (counter, 422 responses) | 10 |
| flagged share of the last 100 cancel-risk predictions (gauge) | 0.1750 |
| latency P50 / P95 / P99 ms (distribution) | 22.00 / 1023.05 / 7369.43 |

**Why P99 matters more than the average:** the average hides the slow tail - here the few assistant calls that run the language model take far longer than a model prediction - while the P99 is the delay that one request in a hundred actually experiences, so it is the number a latency target and an alert must be set on.

The 20 sample log lines are pasted in `docs/verification_log.md`.
<!-- end:monitoring -->

<!-- section:drift -->

## Drift detection (task 5)

`mlops/drift.py` compares each input with `data/train.csv` (the reference) using the two-sample Kolmogorov-Smirnov test and the Population Stability Index: 10 bins whose edges are the reference deciles, duplicate edges dropped (the bins actually used are reported), outer edges opened to minus and plus infinity, empty bins given share 1e-4, missing values ignored. Weather uses four categories (clear, rain, heavy_rain, missing). Status: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. `prep_time_min` is monitored as a data input although the leakage register kept it out of the model.

**(a) Reference (train, 9,568 rows) vs test (2,392 rows):**

| feature | model feature | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.0142 | 0.8471 | 0.0031 | no drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 |  |  | 0.0007 | no drift |

**(b) Reference vs a shifted copy of the test set:** `distance_km` increased by 4, and 414 rows of other weather values (missing included) relabelled heavy_rain at random (seed 42), taking heavy_rain from 184 to 598 of 2,392 rows (25 percent):

| feature | model feature | bins used | KS statistic | KS p-value | PSI | status |
|---|---|---|---|---|---|---|
| items | yes | 6 | 0.0080 | 0.9996 | 0.0007 | no drift |
| order_value_inr | yes | 10 | 0.0133 | 0.8861 | 0.0017 | no drift |
| distance_km | yes | 10 | 0.6178 | 0.0000 | 4.8945 | significant drift |
| prep_time_min | not a model feature | 10 | 0.0144 | 0.8324 | 0.0030 | no drift |
| rider_load | yes | 5 | 0.0048 | 1.0000 | 0.0009 | no drift |
| promo_used | yes | 1 | 0.0080 | 0.9996 | 0.0000 | no drift |
| weather | yes | 4 |  |  | 0.2326 | significant drift |

The unshifted test set shows no feature with PSI above 0.2, as expected from a random split. The shifted set is flagged on distance_km, weather. Features with few distinct values use fewer bins (`promo_used` collapses to one bin, so its PSI is 0 by definition - a share change there is still caught by the KS test). Both tables are also saved as `reports/drift_results.csv`.

**Retraining rule:** any model feature with PSI above 0.2 for two consecutive weekly checks, or a monitored business metric (ETA RMSE on delivered orders, cancel-risk precision at the threshold) degrading more than 10 percent from its release value, triggers a retraining on the latest 90 days of data, which must pass `mlops/pipeline_gates.py` before release. A single week between 0.1 and 0.2 only raises a monitoring ticket, so that seasonal blips do not cause needless retraining.
<!-- end:drift -->

<!-- section:fairness -->

## Responsible AI (task 6)


### (i) Fairness of the cancel-risk flag across cities

Test set, XGBClassifier at the saved threshold 0.6. Selection rate = share of orders flagged; true-positive rate = share of cancellations flagged; false-positive rate = share of completed orders flagged; precision = share of flagged orders that were cancelled.

| city | orders | cancellations | flagged | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 84 | 0.162 | 0.545 | 0.136 | 0.214 |
| Delhi | 450 | 25 | 64 | 0.142 | 0.600 | 0.115 | 0.234 |
| Hyderabad | 426 | 29 | 69 | 0.162 | 0.586 | 0.131 | 0.246 |
| Mumbai | 525 | 29 | 99 | 0.189 | 0.621 | 0.163 | 0.182 |
| Pune | 473 | 41 | 77 | 0.163 | 0.488 | 0.132 | 0.260 |

| measure | value |
|---|---|
| demographic parity difference (max - min selection rate) | 0.046 |
| equal-opportunity difference (max - min true-positive rate) | 0.133 |
| selection ratio (lowest / highest selection rate) | 0.754 |
| selection ratio below 0.80 (flagged)? | yes |

**Interpretation:** the selection rate runs from 14.2% in Delhi to 18.9% in Mumbai (ratio 0.75, below the 0.80 rule of thumb). Each city has only 25 to 41 cancellations in the test set: one cancellation more or less moves a city's true-positive rate by 2% to 4%, so the equal-opportunity difference of 0.13 rests on a handful of orders and cannot, on its own, prove or rule out a biased model. Selection-rate differences also partly reflect real differences in risk (distance, weather, cash on delivery), not only the model. The honest conclusion is to keep measuring on more data before acting.

**Mitigation:** per-city thresholds chosen so that the true-positive rate is equal across cities (equal opportunity). **Trade-off:** the total cost rises slightly, because some cities then use a threshold away from the cost optimum, and using city to set thresholds treats customers differently by location, which must itself be justified and documented.
<!-- end:fairness -->

<!-- section:privacy -->

### (ii) Privacy: classification of every column of every generated data file

38 columns and keys in the six CSV files and two JSON files (the script asserts that the table lists exactly the columns in each file): 19 non-identifying, 15 quasi-identifier, 4 direct identifier.

| file | column / key | class | reason |
|---|---|---|---|
| orders.csv | order_id | quasi-identifier | record key; links an order to a customer through customer_id |
| orders.csv | customer_id | direct identifier | points to one person |
| orders.csv | restaurant_id | quasi-identifier | with time and distance it narrows down where a person ordered |
| orders.csv | order_ts | quasi-identifier | exact time of a person's activity |
| orders.csv | city | quasi-identifier | location |
| orders.csv | items | non-identifying | order size |
| orders.csv | order_value_inr | quasi-identifier | spending, identifying in combination |
| orders.csv | distance_km | quasi-identifier | with the restaurant it approximates a home location |
| orders.csv | prep_time_min | non-identifying | kitchen operations |
| orders.csv | rider_load | non-identifying | fleet operations |
| orders.csv | weather | non-identifying | environment |
| orders.csv | payment_mode | quasi-identifier | payment behaviour |
| orders.csv | promo_used | non-identifying | flag |
| orders.csv | delivery_time_min | non-identifying | outcome |
| orders.csv | cancelled | non-identifying | outcome |
| orders.csv | refund_issued | non-identifying | outcome |
| customers.csv | customer_id | direct identifier | points to one person |
| customers.csv | city | quasi-identifier | location |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile |
| customers.csv | avg_order_value_inr | quasi-identifier | spending profile |
| customers.csv | promo_share | quasi-identifier | behavioural profile |
| customers.csv | late_night_share | quasi-identifier | behavioural profile, sensitive habits |
| restaurants.csv | restaurant_id | non-identifying | a business, not a person |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| interactions.csv | user_id | direct identifier | points to one person |
| interactions.csv | restaurant_id | quasi-identifier | a person's preferences in combination |
| interactions.csv | rating | non-identifying | score |
| tickets.csv | ticket_id | quasi-identifier | record key |
| tickets.csv | text | direct identifier | free text can contain names, phone numbers, e-mail addresses |
| tickets.csv | category | non-identifying | label |
| anomaly_truth.csv | order_id | quasi-identifier | record key linking to an order |
| help_center.json | doc_id | non-identifying | policy key |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic evaluation question |
| golden_set.json | expected_doc_id | non-identifying | policy key |

**Pseudonymisation** replaces an identifier with a token (for example a keyed hash) so the data can no longer be linked to a person without extra information that is kept separately. **Anonymisation** removes or generalises identifying information irreversibly, so that no one, holding any extra information, can re-identify a person.

**Decision for the prediction logs: store identifiers not at all.** Monitoring needs only the timestamp, model version, endpoint, prediction, confidence and latency - none of which needs to know who the customer is. Pseudonymised IDs would still be personal data (the key re-links them), would need key management and retention rules, and combined with timestamps could re-identify people. If a support case ever needs a link to an order, a separate access-controlled request-ID table with a short retention period is safer than putting IDs in every log line.
<!-- end:privacy -->

<!-- section:documentation -->

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and by city, weather and payment mode, limitations, ethical considerations; their metric tables are written by this script) and `docs/decisions.md` (decision records with context, decision and consequence, plus a risk register). Headline numbers: ETA test RMSE 5.580 min vs baseline 14.750; cancel-risk PR-AUC 0.337 vs no-skill 0.066.
<!-- end:documentation -->

<!-- section:oversight -->

### (iv) Human oversight: cancel-risk bands

The band edges come from the Part B Stage 2 cost sweep (out-of-fold training probabilities, the same 5 stratified folds, thresholds 0.05 to 0.95). The medium band starts at the saved cost-optimal threshold **0.6** (INR 120 per missed cancellation against INR 15 per unnecessary message). The high band starts where the same sweep is optimal when an intervention costs INR 60, the assumed cost of a support agent's call: **0.85**. Counts are for the test set, scaled to 1,000 orders.

| band | rule | action | orders per 1,000 | cancel rate in band | cancellations per 1,000 | action cost per 1,000 orders (INR) |
|---|---|---|---|---|---|---|
| low | p < 0.6 | no action | 835.70 | 0.03 | 28.85 | 0.00 |
| medium | 0.6 <= p < 0.85 | proactive confirmation message | 135.87 | 0.17 | 22.58 | 2,038.04 |
| high | p >= 0.85 | human support call | 28.43 | 0.50 | 14.21 | 1,705.69 |

**Cost implication:** about INR 3,744 of messages and calls per 1,000 orders, while the cancellations left in the no-action band cost about INR 3,462 per 1,000 orders if missed. Calls go only to the band where they pay for themselves, and the model never acts alone: every high-band order reaches a person, who can also override the score.
<!-- end:oversight -->
