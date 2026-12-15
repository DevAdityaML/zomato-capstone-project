# Model card - delivery-time (ETA) model

**Model:** `models/eta_pipeline.joblib` - scikit-learn pipeline: `build_features` -> imputation, scaling and
one-hot encoding -> Lasso. Built by `scripts/partB_eta_model.py`; served by `/predict/eta`.

## Intended use
Estimate the delivery time in minutes at the moment an order is placed, to show customers a promised time and to
plan rider dispatch. Not for judging riders or restaurants individually, and not for orders outside the five cities
and three weather types it was trained on.

## Training data
`data/train.csv`: 9,568 fictional orders (stratified 80 percent split, seed 42) from the course generator,
five Indian cities. Only inputs known when the order is placed are used (13 numeric and 5 categorical features);
`prep_time_min` and other post-order columns were excluded by the Part B leakage register.

## Metrics (test set, 2,392 orders)
Overall RMSE **5.580 min** against **14.750 min** for always predicting the training mean
(62.2% lower).

By city:

| city | orders | RMSE (min) | mean error (min) |
|---|---|---|---|
| Bengaluru | 518 | 5.280 | -0.016 |
| Delhi | 450 | 5.479 | -0.166 |
| Hyderabad | 426 | 5.433 | 0.064 |
| Mumbai | 525 | 5.421 | -0.193 |
| Pune | 473 | 6.258 | 0.291 |

By weather:

| weather | orders | RMSE (min) | mean error (min) |
|---|---|---|---|
| clear | 1,670 | 5.623 | -0.008 |
| heavy_rain | 184 | 5.061 | 0.426 |
| missing | 46 | 6.443 | -2.481 |
| rain | 492 | 5.531 | 0.061 |

## Limitations
- Trained on synthetic data; real deliveries have traffic, events and restaurant delays it has never seen.
- Errors grow with distance and in heavy rain; a single number hides that uncertainty (the API's confidence value
  falls with distance for this reason).
- Drift in distance or weather (see the drift tables) makes the estimates unreliable until retrained.

## Ethical considerations
An optimistic ETA shifts pressure onto riders to drive faster; the estimate should never be used as a rider
performance target. Systematic under-estimation in one city would mean worse service promises there, so the
per-city errors above are monitored.
