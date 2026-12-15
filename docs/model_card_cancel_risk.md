# Model card - cancellation-risk model

**Model:** `models/cancel_pipeline.joblib` - pipeline: `build_features` -> preprocessing -> XGBClassifier; decision
threshold **0.6** in `models/cancel_threshold.json`, chosen on out-of-fold training probabilities to minimise
expected cost (INR 120 per missed cancellation, INR 15 per unnecessary
confirmation). Built by `scripts/partB_cancel_risk.py`; served by `/predict/cancel-risk`.

## Intended use
Rank new orders by the risk of cancellation so the team can send a confirmation message or, for the highest risk, a
support call (see the oversight bands). It must never cancel an order, block a customer or change prices on its own.

## Training data
`data/train.csv`: 9,568 fictional orders, 6.5% cancelled (an imbalanced
target), same features as the ETA model.

## Metrics (test set, 2,392 orders, cancel rate 6.6%)
PR-AUC **0.337** (no-skill level 0.066); at the threshold: precision
**0.224**, recall **0.561**, 393 orders flagged.

By city:

| city | orders | cancel rate | PR-AUC | precision | recall |
|---|---|---|---|---|---|
| Bengaluru | 518 | 0.064 | 0.209 | 0.214 | 0.545 |
| Delhi | 450 | 0.056 | 0.431 | 0.234 | 0.600 |
| Hyderabad | 426 | 0.068 | 0.295 | 0.246 | 0.586 |
| Mumbai | 525 | 0.055 | 0.394 | 0.182 | 0.621 |
| Pune | 473 | 0.087 | 0.433 | 0.260 | 0.488 |

By payment mode:

| payment_mode | orders | cancel rate | PR-AUC | precision | recall |
|---|---|---|---|---|---|
| card | 466 | 0.049 | 0.224 | 0.193 | 0.478 |
| cod | 482 | 0.131 | 0.464 | 0.246 | 0.746 |
| upi | 1,227 | 0.051 | 0.284 | 0.206 | 0.435 |
| wallet | 217 | 0.041 | 0.213 | 0.214 | 0.333 |

## Limitations
- Probabilities from a model trained with class re-weighting (scale_pos_weight) are not calibrated: read them as a ranking score, not as a literal chance of cancellation.
- Few cancellations per city (see the fairness table), so per-segment numbers are noisy.
- Synthetic data; real cancellation reasons (customer changed mind, restaurant closed) are richer.

## Ethical considerations
Cash on delivery is a strong signal of risk; acting on it could treat customers without digital payment worse.
Interventions are therefore limited to a reminder or a helpful call, never a refusal of service, and selection rates
by city are reviewed (fairness section of the Part E report).
