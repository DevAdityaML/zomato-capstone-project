# Part B Stage 1 - Delivery-time (ETA) regression model

All numbers are produced by `scripts/partB_eta_model.py`. Model choices use 5-fold cross-validation on the training set (shuffle, seed 42) or the fixed ETA validation split (80/20 of the training set, seed 42). The test set is used only for reporting figures and, once, for the FINAL row of the experiment log.

Training rows: 9,568; test rows: 2,392; ETA validation split: 7,654 fit / 1,914 validation. data_version (SHA-256 of data/train.csv with LF line endings, as stored in git): `00e17bb4d25310fac693d2bebc54a64cba72cacb88742595b17b18d3ea43919d`.


## 1. Problem framing (task 1)

- **Business brief:** show customers a delivery time they can trust.
- **ML problem:** supervised **regression**; target `delivery_time_min` (minutes from order to doorstep), predicted at the moment the order is placed.
- **Success metric:** RMSE in minutes (penalises large misses, which hurt trust most); MAE and R-squared are reported alongside.
- **Baseline:** predict the training-set mean (53.92 min) for every order. Baseline test RMSE = **14.750 min** (reporting figure, not used for any choice).
- **Success criterion:** the final model must cut test RMSE by at least 30%, i.e. to at most **10.325 min**.


## 2. Feature engineering and leakage register (task 2)

`src/features.py::build_features(df, freq_counts)` is the first step of every pipeline, as `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})`. It (a) joins restaurants.csv (cuisine, rating, avg_prep_min, price_tier); (b) extracts the order hour and a peak flag for 19:00-21:59; (c) encodes the hour cyclically as sin and cos; (d) frequency-encodes restaurant_id from `freq_counts`, the number of training orders per restaurant (0 for an unseen id); (e) adds the interaction `distance_x_rain` (distance times a rain-or-heavy-rain indicator) and the binned feature `distance_band` (0-2, 2-5, 5+ km).

The frequency counts are computed once from the whole training set. They use no target value, so computing them on the training set before cross-validation leaks nothing about delivery time; they are frozen inside the pickled pipeline and never recomputed from new data.

Preprocessing after that step (a ColumnTransformer inside the same pipeline, fitted on training data only): numeric features -> median imputation + standard scaling; categorical features -> most-frequent imputation + one-hot encoding with unknown categories ignored. Linear-family models use `OneHotEncoder(drop="first")`; tree models keep every dummy.

Numeric features (13): items, order_value_inr, distance_km, rider_load, promo_used, rating, avg_prep_min, price_tier, hour_sin, hour_cos, is_peak, restaurant_freq, distance_x_rain. Categorical features (5): city, weather, payment_mode, cuisine, distance_band.

**Rank check (linear family):** design matrix with intercept has 30 columns and rank **30** (full column rank). For comparison, keeping every dummy gives 35 columns but rank only 30, because each variable's dummies sum to 1 like the intercept.

**Leakage register** (columns of orders.csv excluded from the ETA feature set):

| column | decision | reason |
|---|---|---|
| order_id | excluded | identifier; carries no information about delivery time |
| customer_id | excluded | identifier with ~1,800 values; would memorise customers rather than learn |
| delivery_time_min | excluded (target) | the value being predicted |
| cancelled | excluded | outcome known only after the order ends |
| refund_issued | excluded | recorded after the order outcome; leaks it |
| is_value_outlier | excluded | Part A audit flag, a function of order_value_inr, which is already a feature |
| prep_time_min | excluded | actual kitchen time, measured after the food is ready; NOT known when the estimate is shown. The restaurant's average prep time (avg_prep_min from restaurants.csv) is known and is used instead |
| rider_load | kept | number of orders already assigned to the rider; the dispatch system knows it when the order is assigned and the estimate is shown |
| order_ts | transformed | raw timestamp not used; hour, peak flag and sin/cos derived from it |
| restaurant_id | transformed | raw id not used; frequency-encoded and joined to restaurant attributes |


## 3. Linear regression and k-nearest neighbours (task 3)

**Linear regression - three largest coefficients** (numeric features are standardised, so their raw coefficient is minutes per one standard deviation; the per-unit effect is also given):

| feature | coefficient | meaning in minutes |
|---|---|---|
| cat__weather_heavy_rain | 14.0295 | weather = heavy_rain is +14.03 min compared with the baseline category weather = clear (a difference, not an absolute effect) |
| num__distance_km | 11.2642 | +1 standard deviation (2.71 units) of distance_km adds 11.26 min; that is 4.15 min per unit |
| cat__weather_rain | 5.9628 | weather = rain is +5.96 min compared with the baseline category weather = clear (a difference, not an absolute effect) |

Baseline (dropped) categories: city = Bengaluru, weather = clear, payment_mode = card, cuisine = Biryani, distance_band = long_5km_plus.

**kNN: mean 5-fold CV RMSE per k** (features scaled; best k = **13**):

| k | mean CV RMSE | std CV RMSE |
|---|---|---|
| 3 | 8.1619 | 0.2609 |
| 5 | 7.7382 | 0.2101 |
| 7 | 7.5381 | 0.2359 |
| 9 | 7.4663 | 0.2577 |
| 11 | 7.4222 | 0.2564 |
| 13 | 7.4188 | 0.2522 |
| 15 | 7.4231 | 0.2401 |
| 17 | 7.4337 | 0.2366 |
| 19 | 7.4502 | 0.2375 |
| 21 | 7.4652 | 0.2332 |
| 23 | 7.4735 | 0.2366 |
| 25 | 7.4899 | 0.2424 |
| 27 | 7.5076 | 0.2385 |
| 29 | 7.5303 | 0.2388 |
| 31 | 7.5412 | 0.2337 |


## 4. Regularisation: Ridge, Lasso, ElasticNet (task 4)

Penalty strength alpha searched over a logarithmic grid of 11 values from 0.001 to 100 (ElasticNet also over l1_ratio 0.2, 0.5, 0.8), each by 5-fold CV on the training set.

| alpha | ridge CV RMSE | lasso CV RMSE | elasticnet best CV RMSE (over l1_ratio) |
|---|---|---|---|
| 0.0010 | 5.4174 | 5.4167 | 5.4169 |
| 0.0032 | 5.4174 | 5.4156 | 5.4164 |
| 0.0100 | 5.4174 | 5.4142 | 5.4184 |
| 0.0316 | 5.4174 | 5.4175 | 5.4475 |
| 0.1000 | 5.4174 | 5.4606 | 5.6012 |
| 0.3162 | 5.4174 | 5.7786 | 5.9839 |
| 1.0000 | 5.4174 | 6.4877 | 6.9394 |
| 3.1623 | 5.4175 | 8.6740 | 9.8533 |
| 10.0000 | 5.4185 | 13.5031 | 13.4118 |
| 31.6228 | 5.4273 | 14.5551 | 14.4000 |
| 100.0000 | 5.4812 | 14.5551 | 14.5551 |

Chosen: Ridge {'alpha': 0.31622776601683794}; Lasso {'alpha': 0.01}; ElasticNet {'alpha': 0.0031622776601683794, 'l1_ratio': 0.8}.

**Lasso sets 10 of 29 coefficients exactly to zero:** num__items, num__rating, num__hour_sin, num__restaurant_freq, cat__city_Delhi, cat__city_Mumbai, cat__city_Pune, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza. A zeroed dummy means that category is no different from its baseline category; a zeroed numeric feature adds nothing once the others are known. Ridge sets 0 to zero.

Why: Lasso's L1 penalty (sum of absolute coefficients) has a corner at zero, so the optimum often sits exactly at zero for weak features; Ridge's L2 penalty (sum of squares) is smooth at zero and only shrinks coefficients towards zero without reaching it.


## 5. Tree ensembles (task 5)

ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` defined once in `src/features.py::eta_validation_split` and reused for every val_rmse, this comparison and XGBoost early stopping.

| random forest (200 trees, min_samples_leaf 5) | value |
|---|---|
| out-of-bag R-squared (80% part) | 0.8370 |
| R-squared on the 20% ETA validation split | 0.8357 |
| R-squared on the test set (reporting figure) | 0.8320 |

The out-of-bag and validation R-squared agree closely (difference 0.0012): each tree's out-of-bag rows act as a built-in held-out set, so OOB is an honest estimate without spending data.

**XGBoost with early stopping:** up to 2,000 trees, learning rate 0.05, stopping after 50 rounds without improvement on the ETA validation split. **Best iteration: 146** (validation RMSE 5.493).

**Random forest - top five features by two methods:**

| rank | impurity-based | impurity importance | permutation (validation split) | RMSE increase when shuffled (min) |
|---|---|---|---|---|
| 1 | num__distance_km | 0.6699 | num__distance_km | 9.8730 |
| 2 | num__avg_prep_min | 0.1292 | num__avg_prep_min | 2.8850 |
| 3 | num__distance_x_rain | 0.0570 | num__distance_x_rain | 1.3861 |
| 4 | num__rider_load | 0.0305 | num__rider_load | 0.7318 |
| 5 | num__is_peak | 0.0238 | num__is_peak | 0.7153 |

Here both methods give the same top five in the same order. They can disagree because impurity importance is measured on the training data and favours features with many possible split points (continuous or high-cardinality), while permutation importance measures how much the validation error rises when one feature is shuffled; correlated features (distance_km, distance_x_rain, distance_band) also share credit differently under the two methods.


## 6. Validation protocol, tuning and experiment log (task 6)

Protocol: (1) 5-fold CV on the training set ranks every configuration; (2) the ETA validation split gives a second, single-split check (val_rmse) and is the only data used for early stopping; (3) the configuration with the lowest mean CV RMSE is refit on the whole training set; (4) the test set is evaluated once for that model (FINAL row).

Tuning: **exhaustive grid search** over the random forest (max_depth in {None, 12} x min_samples_leaf in {5, 15}, 4 configurations x 5 folds) and **randomised search** over XGBoost (20 sampled configurations of n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight). No estimator inside cross-validation or a search uses early stopping.

`experiments/experiment_log.csv` (16 rows, 15 runs + FINAL):

| run_id | model | cv_rmse_mean | cv_rmse_std | val_rmse | test_rmse | test_mae | test_r2 |
|---|---|---|---|---|---|---|---|
| R01 | baseline_mean | 14.5551 | 0.2913 | 14.3093 |  |  |  |
| R02 | linear_regression | 5.4174 | 0.1694 | 5.4152 |  |  |  |
| R03 | knn | 7.4188 | 0.2522 | 7.2876 |  |  |  |
| R04 | ridge | 5.4174 | 0.1694 | 5.4150 |  |  |  |
| R05 | lasso | 5.4142 | 0.1690 | 5.4089 |  |  |  |
| R06 | elasticnet | 5.4164 | 0.1693 | 5.4107 |  |  |  |
| R07 | random_forest | 5.8497 | 0.1655 | 5.7990 |  |  |  |
| R08 | xgboost_early_stopped | 5.5373 | 0.1717 | 5.4930 |  |  |  |
| R09 | random_forest_grid | 5.8535 | 0.1648 | 5.7973 |  |  |  |
| R10 | random_forest_grid | 5.9445 | 0.1488 | 5.8923 |  |  |  |
| R11 | random_forest_grid | 5.8449 | 0.1636 | 5.7863 |  |  |  |
| R12 | random_forest_grid | 5.9444 | 0.1485 | 5.8925 |  |  |  |
| R13 | xgboost_random_search | 5.4997 | 0.1792 | 5.4951 |  |  |  |
| R14 | xgboost_random_search | 5.5069 | 0.1829 | 5.5035 |  |  |  |
| R15 | xgboost_random_search | 5.5384 | 0.1747 | 5.5371 |  |  |  |
| FINAL | lasso | 5.4142 | 0.1690 | 5.4089 | 5.5800 | 4.1488 | 0.8569 |

**Chosen model: lasso** (run R05, parameters `{"alpha": 0.01}`).

**Result:** test RMSE **5.580 min** vs baseline 14.750 min = **62.2% reduction**; the 30% target (RMSE at most 10.325) is **met**. Test MAE 4.149 min, test R-squared 0.8569.


## 7. Residual and segment analysis on the test set (task 7)

Residual = actual minus predicted. Mean 0.008 min, standard deviation 5.581 min (a mean near 0 means no systematic over- or under-estimation).

**RMSE by city:**

| city | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| Bengaluru | 518 | 5.2795 | 0.0157 | 5.2846 |
| Delhi | 450 | 5.4791 | 0.1655 | 5.4827 |
| Hyderabad | 426 | 5.4333 | -0.0635 | 5.4393 |
| Mumbai | 525 | 5.4211 | 0.1933 | 5.4229 |
| Pune | 473 | 6.2583 | -0.2906 | 6.2582 |

**RMSE by distance band** (cut points 2 km and 5 km; the 91 test orders with missing distance_km fall in no band and are reported separately):

| band | orders | rmse | resid_mean | resid_std |
|---|---|---|---|---|
| short (0-2 km] | 540 | 4.1866 | 0.1385 | 4.1882 |
| medium (2-5 km] | 1,075 | 4.7828 | -0.0838 | 4.7843 |
| long (> 5 km) | 686 | 5.6836 | -0.1517 | 5.6857 |
| distance missing | 91 | 14.1662 | 1.5264 | 14.1618 |

The spread of errors **widens with distance**: residual standard deviation 4.19 (short), 4.78 (medium), 5.69 (long) minutes. So a single number is less trustworthy for far orders: the app should show a range that widens with distance (for example 40-50 min instead of 45 min).

**In business language:** a typical estimate is off by about **4.1 minutes** (MAE), and two-thirds of orders land within roughly +/-6 minutes of the estimate.

**Limitations:** the model is least reliable for **distance missing** orders, where RMSE is highest. It also cannot see events after the order is placed (actual kitchen time, traffic, the rider's other drops), so it gives an expected time, not a guarantee.


## 8. Saved artefact (task 8)

- File: `models/eta_pipeline.joblib` (joblib, compress=3), size **3.3 KB (0.0034 MB)** (limit 25 MB).
- SHA-256: `698e1cca6e515e3a3e62dd238a2b010e7c28eba835a3e0f6c65801308cbdc516`
- Pipeline steps: features -> prep -> model (build_features is the first step).
- Reloaded and used to predict five rows of data/test.csv:

| order_id | actual (min) | predicted (min) |
|---|---|---|
| 100376 | 44.00 | 50.08 |
| 105045 | 60.50 | 58.97 |
| 105272 | 57.00 | 57.50 |
| 104708 | 38.60 | 37.32 |
| 101619 | 58.00 | 58.06 |

**Security:** a joblib/pickle file can run arbitrary code when loaded, so a model file must never be loaded from an untrusted source; check its SHA-256 against the value above before loading.
