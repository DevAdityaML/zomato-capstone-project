# Part B Stage 2 - Cancellation-risk classifier for a rare event

All numbers are produced by `scripts/partB_cancel_risk.py`. Features are the leak-free Stage 1 set built by `src/features.py::build_features` (drop-first one-hot for logistic regression, full one-hot for trees). Every choice uses stratified 5-fold CV on the training set (shuffle, seed 42) or out-of-fold predictions; the test set only reports figures after each choice.


## 1. Framing and imbalance diagnostics (task 9)

**Positive class:** `cancelled = 1` (the order is cancelled). The model predicts it at order time so operations can confirm shaky orders proactively.

| set | completed (0) | cancelled (1) | positive rate |
|---|---|---|---|
| train | 8,942 | 626 | 0.0654 |
| test | 2,235 | 157 | 0.0656 |

- Accuracy of a 'never cancelled' dummy classifier on the test set: **0.9344**.
- Precision-recall AUC of a no-skill classifier = the test positive rate = **0.0656**.

Accuracy is a poor headline metric because the dummy already scores about 93% while catching no cancellation at all; ROC-AUC is also flattering here, because its false-positive rate is divided by the huge number of completed orders, so many false alarms barely move it. Precision-recall AUC focuses only on the rare positive class (how many flags are real and how many cancellations are caught), and its no-skill level equals the positive rate, so it shows real progress honestly.


## 2. Leakage audit with evidence (task 10)

A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC **0.9978** (reporting figure). The same model without them reaches 0.8070.

Why they are unavailable at order time: `refund_issued` is recorded after the order's outcome (every cancelled order gets a refund, so it almost restates the label); `delivery_time_min` only exists once the food has been delivered, which is after the moment we must predict. A model that uses them looks excellent offline and is useless in production, so both are removed and the leak-free feature set is used for everything below.

**Leakage register for the cancellation model** (adds to the Stage 1 register; the availability decisions for prep_time_min and rider_load are unchanged):

| column | decision | reason |
|---|---|---|
| cancelled | excluded (target) | the value being predicted |
| refund_issued | excluded | recorded after the outcome; near-copy of the label (demo AUC above) |
| delivery_time_min | excluded (new for this model) | known only after delivery, which is after order time |
| order_id, customer_id | excluded | identifiers |
| is_value_outlier | excluded | audit flag derived from order_value_inr, already a feature |
| prep_time_min | excluded (same as Stage 1) | actual kitchen time is measured after cooking; avg_prep_min is used instead |
| rider_load | kept (same as Stage 1) | orders already assigned to the rider are known to dispatch when the order is placed |


## 3. Logistic regression (task 11)

**Default settings, threshold 0.5 (test set):**

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 2,228 | 7 |
| actual 1 (cancelled) | 144 | 13 |

Five test orders: the model outputs a probability; `predict` turns it into a class by comparing with 0.5.

| order_id | actual | P(cancel) | predicted class (P >= 0.5) |
|---|---|---|---|
| 100376 | 0 | 0.0212 | 0 |
| 105045 | 0 | 0.2219 | 0 |
| 105272 | 0 | 0.0099 | 0 |
| 104708 | 0 | 0.0079 | 0 |
| 101619 | 1 | 0.5448 | 1 |

Hand check from the confusion-matrix cells (asserted equal to scikit-learn within 1e-12):

| metric | by hand | library |
|---|---|---|
| precision = TP / (TP + FP) | 13 / (13 + 7) = 0.650000 | 0.650000 |
| recall = TP / (TP + FN) | 13 / (13 + 144) = 0.082803 | 0.082803 |
| F1 = 2PR / (P + R) | 0.146893 | 0.146893 |

At 0.5 the default model is cautious: predicted probabilities rarely exceed 0.5 for a 6.5% event, so it flags few orders and misses most cancellations (low recall).

**With class weights inversely proportional to class frequency** (`class_weight="balanced"`, threshold 0.5):

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 1,652 | 583 |
| actual 1 (cancelled) | 41 | 116 |

| model | precision | recall | F1 |
|---|---|---|---|
| LR default | 0.6500 | 0.0828 | 0.1469 |
| LR class-weighted | 0.1660 | 0.7389 | 0.2710 |

Weighting makes each cancellation count about 14 times more in the loss, so the model flags far more orders: recall rises sharply while precision falls.


## 4. Resampling inside the validation loop: five approaches (task 12)

Stratified 5-fold CV on the training set (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), the same folds for every approach. XGBoost uses `scale_pos_weight = 14.284` (training negatives / positives). SMOTE runs inside an `imblearn.pipeline.Pipeline` with steps `features -> prep -> smote -> model`: during cross-validation the sampler is fitted and applied only when the pipeline is fitted on a training fold; when the pipeline predicts on the validation fold (or the test set) the sampler is skipped, so those rows are never oversampled.

Mean cross-validated metrics (precision, recall and F1 at threshold 0.5), sorted by PR-AUC:

| approach | precision | recall | F1 | PR-AUC | PR-AUC fold std | ROC-AUC |
|---|---|---|---|---|---|---|
| (e) XGBoost, scale_pos_weight | 0.1729 | 0.6071 | 0.2690 | 0.2637 | 0.0331 | 0.7748 |
| (a) logistic regression, default | 0.5270 | 0.0575 | 0.1032 | 0.2596 | 0.0329 | 0.7788 |
| (d) random forest, class weights | 0.2464 | 0.4138 | 0.3083 | 0.2594 | 0.0351 | 0.7713 |
| (b) logistic regression, class weights | 0.1529 | 0.6854 | 0.2499 | 0.2513 | 0.0320 | 0.7769 |
| (c) logistic regression + SMOTE (training folds only) | 0.1507 | 0.6790 | 0.2466 | 0.2510 | 0.0318 | 0.7741 |

**Chosen by the stated criterion (highest mean CV PR-AUC): (e) XGBoost, scale_pos_weight.** The gap to the second-best approach ((a) logistic regression, default) is 0.0041, smaller than one fold standard deviation, so this is a **near-tie**: the data cannot really separate the two, and the choice follows the rule rather than a clear win. Every approach whose mean lies within one fold standard deviation of the best is effectively tied: (e) XGBoost, scale_pos_weight, (a) logistic regression, default, (d) random forest, class weights, (b) logistic regression, class weights, (c) logistic regression + SMOTE (training folds only).


## 5. Interpretable tree and pruning (task 13)

| decision tree (Gini) | depth | leaves | train PR-AUC | test PR-AUC | train - test gap |
|---|---|---|---|---|---|
| unpruned (no depth limit) | 21 | 746 | 1.0000 | 0.0834 | 0.9166 |
| pruned (max_depth 4, min_samples_leaf 50) | 4 | 14 | 0.2033 | 0.2041 | -0.0008 |

The unpruned tree memorises the training set (train PR-AUC 1.000) but generalises poorly (test 0.083); pruning shrinks the gap from 0.917 to -0.001 and improves the test PR-AUC, trading memorisation for rules that hold on new orders.

**Root-node Gini impurity by hand:** p(cancelled) = 626 / 9568 = 0.065426; Gini = 1 - (p1^2 + p0^2) = 1 - (0.065426^2 + 0.934574^2) = **0.122291610**; library root impurity = 0.122291610 (asserted equal within 1e-9).

**Pruned tree rules** (`export_text`, depth 4, `show_weights=True`; thresholds are on scaled numeric features or 0/1 dummies; each leaf shows [completed, cancelled] training orders, so even leaves whose majority class is 0 reveal where cancellations concentrate):

```
|--- num__distance_km <= 1.517
|   |--- cat__payment_mode_cod <= 0.500
|   |   |--- num__order_value_inr <= 0.021
|   |   |   |--- num__rider_load <= 0.361
|   |   |   |   |--- weights: [3617.000, 61.000] class: 0
|   |   |   |--- num__rider_load >  0.361
|   |   |   |   |--- weights: [1564.000, 82.000] class: 0
|   |   |--- num__order_value_inr >  0.021
|   |   |   |--- num__rider_load <= 1.073
|   |   |   |   |--- weights: [1423.000, 92.000] class: 0
|   |   |   |--- num__rider_load >  1.073
|   |   |   |   |--- weights: [220.000, 44.000] class: 0
|   |--- cat__payment_mode_cod >  0.500
|   |   |--- num__rider_load <= 1.784
|   |   |   |--- num__order_value_inr <= 0.049
|   |   |   |   |--- weights: [1181.000, 102.000] class: 0
|   |   |   |--- num__order_value_inr >  0.049
|   |   |   |   |--- weights: [232.000, 64.000] class: 0
|   |   |--- num__rider_load >  1.784
|   |   |   |--- weights: [55.000, 37.000] class: 0
|--- num__distance_km >  1.517
|   |--- num__rider_load <= 0.361
|   |   |--- cat__payment_mode_cod <= 0.500
|   |   |   |--- num__order_value_inr <= -0.001
|   |   |   |   |--- weights: [285.000, 22.000] class: 0
|   |   |   |--- num__order_value_inr >  -0.001
|   |   |   |   |--- weights: [104.000, 23.000] class: 0
|   |   |--- cat__payment_mode_cod >  0.500
|   |   |   |--- weights: [75.000, 24.000] class: 0
|   |--- num__rider_load >  0.361
|   |   |--- num__order_value_inr <= -0.161
|   |   |   |--- num__avg_prep_min <= 0.052
|   |   |   |   |--- weights: [39.000, 11.000] class: 0
|   |   |   |--- num__avg_prep_min >  0.052
|   |   |   |   |--- weights: [44.000, 6.000] class: 0
|   |   |--- num__order_value_inr >  -0.161
|   |   |   |--- num__hour_cos <= -1.082
|   |   |   |   |--- weights: [40.000, 13.000] class: 0
|   |   |   |--- num__hour_cos >  -1.082
|   |   |   |   |--- weights: [63.000, 45.000] class: 0
```


## 6. Threshold tuning by business cost (task 14)

Expected cost = (INR 120 x false negatives + INR 15 x false positives) / orders x 1,000. Out-of-fold probabilities of the chosen approach ((e) XGBoost, scale_pos_weight) on the training set, same stratified folds, thresholds 0.05 to 0.95 in steps of 0.01.

Cost curve (every 0.05, plus the minimum):

| threshold | cost_per_1000 |
|---|---|
| 0.05 | 13,123.43 |
| 0.10 | 11,761.08 |
| 0.15 | 10,334.45 |
| 0.20 | 9,086.54 |
| 0.25 | 8,167.85 |
| 0.30 | 7,454.54 |
| 0.35 | 6,847.83 |
| 0.40 | 6,454.33 |
| 0.45 | 6,117.27 |
| 0.50 | 5,927.57 |
| 0.55 | 5,852.32 |
| 0.60 | 5,741.01 |
| 0.65 | 5,849.18 |
| 0.70 | 5,775.50 |
| 0.75 | 6,103.16 |
| 0.80 | 6,410.43 |
| 0.85 | 6,943.46 |
| 0.90 | 7,467.08 |
| 0.95 | 7,807.27 |

**Chosen threshold: 0.60** (lowest out-of-fold cost, INR 5741.0 per 1,000 orders). For reference, flagging every order would cost about INR 14019 and flagging none about INR 7851 per 1,000 orders. Saved to `models/cancel_threshold.json`.

**Applied unchanged to the test set** (chosen model refit on the whole training set):

| threshold | cost per 1,000 orders (INR) | recall | precision | orders flagged |
|---|---|---|---|---|
| 0.6000 | 5,374.1639 | 0.5605 | 0.2239 | 393 |
| 0.5000 | 5,524.6656 | 0.6624 | 0.1854 | 561 |

Confusion matrix at 0.60:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 1,930 | 305 |
| actual 1 (cancelled) | 69 | 88 |

Confusion matrix at 0.50:

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 (completed) | 1,778 | 457 |
| actual 1 (cancelled) | 53 | 104 |

Test PR-AUC of the chosen model: 0.3370 (no-skill 0.0656). A missed cancellation costs 8 times a confirmation call, so the cost-optimal threshold sits well below 0.5: it accepts more calls to avoid wasted dispatches.


## 7. Explanation with SHAP (task 15)

SHAP TreeExplainer on the XGBoost model (the chosen model), computed on the 2,392 preprocessed test orders. Values are in log-odds (XGBoost's raw margin).

**Global importance: five features with the highest mean |SHAP|:**

| rank | feature | mean \|SHAP\| |
|---|---|---|
| 1 | num__rider_load | 0.5112 |
| 2 | num__distance_km | 0.4859 |
| 3 | num__order_value_inr | 0.4567 |
| 4 | cat__payment_mode_cod | 0.4344 |
| 5 | num__promo_used | 0.2523 |

**Three test orders** (additivity asserted: base value + sum of SHAP values = `predict(X, output_margin=True)` within 1e-4):

| order | order_id | P(cancel) | base value (log-odds) | top-3 SHAP contributions (log-odds) | base + sum(SHAP) | model margin |
|---|---|---|---|---|---|---|
| highest predicted risk | 107570 | 0.9587 | 0.1147 | num__distance_km +0.943; cat__weather_heavy_rain +0.745; cat__payment_mode_cod +0.573 | 3.1439 | 3.1439 |
| near the median | 102281 | 0.2663 | 0.1147 | num__restaurant_freq -0.348; cat__payment_mode_cod -0.335; num__rider_load -0.202 | -1.0137 | -1.0137 |
| lowest predicted risk | 104266 | 0.0060 | 0.1147 | num__rider_load -1.304; num__avg_prep_min -1.101; num__promo_used -0.654 | -5.1049 | -5.1049 |

In plain language for an operations manager:

- **highest predicted risk** (order 107570): distance km of 10.66 raises the risk; heavy rain weather raises the risk; payment by cod raises the risk.

- **near the median** (order 102281): restaurant freq of 27.00 lowers the risk; payment by cod lowers the risk; rider load of 2.00 lowers the risk.

- **lowest predicted risk** (order 104266): rider load of 0.00 lowers the risk; avg prep min of 30.90 lowers the risk; promo used of 1 lowers the risk.


## 8. Saved artefacts (task 16)

- `models/cancel_pipeline.joblib`: (e) XGBoost, scale_pos_weight, refit on the whole training set; steps features -> prep -> model (build_features first); 70.0 KB; SHA-256 `2f7a4b5d1f25e58e8b7e267a61004aa96d0adcd3727d63a82a6fd0cffa9b5cfa`.
- `models/cancel_threshold.json`: threshold 0.60, chosen on out-of-fold training probabilities.
- A model file must never be loaded from an untrusted source (joblib can run code on load); verify the hash first.
