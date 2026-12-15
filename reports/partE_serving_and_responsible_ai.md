# Part E - Serving, MLOps, monitoring and responsible AI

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
