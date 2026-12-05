# Part A - Data foundation and statistical audit

All numbers in this report are produced by `scripts/partA_clean_and_audit.py`. The split into training and test sets happens right after cleaning; every fence, median, mode, skewness, correlation and test statistic below is computed on the **training set only**. The test set is only transformed with values learned from the training set.


## 1. Cleaning-step log (task 2)

Missing cells = total missing cells across distance_km, prep_time_min, rider_load and weather.

| step | rows | missing_cells |
|---|---|---|
| raw | 12,400 | 1,245 |
| 1. remove exact duplicates | 12,000 | 1,200 |
| 2. standardise strings (strip, title case, Bangalore, text NA) | 12,000 | 1,440 |
| 3. correct types (order_value_inr to float, order_ts to datetime) | 12,000 | 1,440 |
| 4. remove impossible values (items = 0, distance_km < 0) | 11,960 | 1,437 |
| 5. flag value outliers (train fences) - flagged train 124, test 30 | 11,960 | 1,437 |
| 6. impute with train medians / train mode (train + test) | 11,960 | 0 |

Rows only change at step 1 (400 exact duplicates removed) and step 4 (40 impossible rows removed). The missing count rises by 240 at step 2, where the text `NA` in weather becomes a true missing value. Steps 5 and 6 run after the 80/20 split, so their row count is train + test.


## 2. Assertion checks (task 3)

`run_assertions` in `src/cleaning.py` passed: no duplicate rows; city has exactly Bengaluru, Mumbai, Delhi, Hyderabad, Pune; items >= 1; distance_km > 0 wherever present; every order_ts parsed and inside 2026-01-01 00:00 to 2026-04-30 23:59; order_value_inr numeric.

**Cleaned row count: 11,960** (reference run: 11,960).


## 3. Split, outlier flags and imputation (task 4)

Split: 80/20, `random_state=42`, stratified on `cancelled`. Training rows: 9,568 (cancel rate 0.0654); test rows: 2,392 (cancel rate 0.0656).

| item | value |
|---|---|
| Q1 of order_value_inr (train) | 404.00 |
| Q3 of order_value_inr (train) | 1,066.00 |
| IQR (train) | 662.00 |
| lower fence Q1 - 1.5 IQR | -589.00 |
| upper fence Q3 + 1.5 IQR | 2,059.00 |
| rows flagged in train | 124 |
| rows flagged in test | 30 |

Flagged rows are kept (not removed or capped): the extreme baskets are needed for anomaly detection in Part C.

| column | fill value (learned on train) | statistic |
|---|---|---|
| distance_km | 3.56 | median |
| prep_time_min | 18.20 | median |
| rider_load | 2.00 | median |
| weather | clear | mode |

After imputation both sets have zero missing values (asserted). `data/train.csv` and `data/test.csv` keep their missing values because the Part B pipelines impute inside cross-validation.


## 4. Merge and grouped tables (task 5)

Training set (9,568 rows) left-joined to restaurants.csv (indicator `_merge_restaurant`) and customers.csv (indicator `_merge_customer`, customers.city dropped first). Unmatched rows: restaurant 0, customer 0 (asserted).

**(a) Mean delivery time, order count and cancellation rate by city and weather (training set)**

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.6830 | 1,332 | 0.0593 |
| Bengaluru | rain | 57.9879 | 420 | 0.0524 |
| Bengaluru | heavy_rain | 65.6164 | 140 | 0.1643 |
| Mumbai | clear | 51.4955 | 1,502 | 0.0732 |
| Mumbai | rain | 58.1499 | 431 | 0.0742 |
| Mumbai | heavy_rain | 64.6113 | 186 | 0.1344 |
| Delhi | clear | 51.3877 | 1,304 | 0.0521 |
| Delhi | rain | 57.2132 | 409 | 0.0465 |
| Delhi | heavy_rain | 64.7141 | 149 | 0.1342 |
| Hyderabad | clear | 51.4180 | 1,249 | 0.0568 |
| Hyderabad | rain | 56.6504 | 365 | 0.0630 |
| Hyderabad | heavy_rain | 65.8387 | 119 | 0.1176 |
| Pune | clear | 51.6214 | 1,372 | 0.0510 |
| Pune | rain | 57.2152 | 428 | 0.0561 |
| Pune | heavy_rain | 67.6938 | 162 | 0.1605 |

**(b) Share of orders with delivery_time_min above 60, by city (training set)**

| city | pct_over_60_min |
|---|---|
| Bengaluru | 30.2854 |
| Mumbai | 30.1085 |
| Delhi | 30.7197 |
| Hyderabad | 29.1979 |
| Pune | 30.0204 |


## 5. NumPy re-computation (task 6)

Boolean masks of shape (5, N) for city and (3, N) for weather are combined by broadcasting into a (5, 3, N) mask; sums over axis 2 give totals and counts. No Python loop runs over rows.

| city (rows) / weather (cols) | clear | rain | heavy_rain |
|---|---|---|---|
| Bengaluru | 51.6830 | 57.9879 | 65.6164 |
| Mumbai | 51.4955 | 58.1499 | 64.6113 |
| Delhi | 51.3877 | 57.2132 | 64.7141 |
| Hyderabad | 51.4180 | 56.6504 | 65.8387 |
| Pune | 51.6214 | 57.2152 | 67.6938 |

Maximum absolute difference from pandas: per-city percentage 0.00e+00; 5x3 matrix 1.42e-14 (both asserted below 1e-6).


## 6. Exploratory analysis on the training set (task 7)

**Skewness** (scipy.stats.skew, training set):

| column | skewness (raw) | skewness after log1p |
|---|---|---|
| delivery_time_min | 0.7171 | -0.0730 |
| order_value_inr | 10.5761 | 0.6739 |

**Three features most correlated with delivery_time_min** (Pearson, training set, pairwise complete rows; outcome columns cancelled and refund_issued and identifiers excluded):

| feature | pearson_r |
|---|---|
| distance_km | 0.7975 |
| prep_time_min | 0.3759 |
| rider_load | 0.1939 |

**Data-quality table** (counts on the raw file after exact duplicates are removed; the 400 exact duplicates themselves were removed by cleaning step 1):

| dimension | defect found | rows affected | fixed by |
|---|---|---|---|
| accuracy | items equal to 0; negative distance_km (-1.0) | 25 + 15 = 40 | cleaning step 4 (rows removed) |
| completeness | empty cells in distance_km, prep_time_min, rider_load; weather stored as text NA | 1200 empty cells + 240 text NA | cleaning step 2 (NA -> missing); imputed after split (task 4) |
| consistency | two date formats; city case, spaces and 'Bangalore'; order value stored as 'INR 1,240' | 2400 day-first dates; 1438 city variants; 1200 text values | cleaning step 2 (city) and step 3 (dates, values) |
| timeliness | timestamps outside 2026-01-01..2026-04-30 or after the sprint start | none found, 0 rows | no fix needed; checked by assertion (task 3) |


## 7. Hypothesis tests on the imputed training set (task 8), alpha = 0.05


### Test 1 - clear vs rain delivery time

| sample (500 rows, random_state=42) | Shapiro-Wilk W | p-value | looks normal at 0.05? | mean (min) |
|---|---|---|---|---|
| clear | 0.965823 | 2.175e-09 | no | 51.50 |
| rain | 0.982344 | 9.232e-06 | no | 58.28 |

At least one sample fails the Shapiro-Wilk check (p < 0.05), so the t-test's normality assumption is doubtful and the rank-based Mann-Whitney U test is used instead.

- H0: delivery time has the same distribution (location) in clear and rain weather.
- H1: delivery time differs between clear and rain weather (two-sided).
- Test: Mann-Whitney U test; statistic = 89128.5000; p-value = 3.996e-15; alpha = 0.05.

- Decision: reject H0 - orders in rain take longer to deliver (sample means 58.3 vs 51.5 min), so the ETA shown to customers should account for rain.


### Test 2 - delivery time across the five cities

| city | orders | mean delivery (min) | median delivery (min) |
|---|---|---|---|
| Bengaluru | 1,892 | 54.11 | 52.40 |
| Mumbai | 2,119 | 54.00 | 51.90 |
| Delhi | 1,862 | 53.73 | 52.00 |
| Hyderabad | 1,733 | 53.51 | 51.50 |
| Pune | 1,962 | 54.17 | 52.50 |

- H0: delivery time has the same distribution in all five cities.
- H1: at least one city differs.
- Test: Kruskal-Wallis H test (normality failed in test 1, so ANOVA is not used); statistic = 2.9936; p-value = 0.5589; alpha = 0.05.

- Decision: fail to reject H0 - we found no evidence that delivery times differ between cities, so one ETA model can serve all five cities without a city-specific adjustment.


### Test 3 - payment mode vs cancellation (chi-square test of independence)

Observed frequencies (rows: payment_mode; columns: cancelled = 0, 1):

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

Expected frequencies under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1,810.27 | 126.73 |
| cod | 1,701.86 | 119.14 |
| upi | 4,577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

Cancellation rate by payment mode: card 0.050, cod 0.136, upi 0.050, wallet 0.042.

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.
- Test: chi-square test of independence; chi2 = 182.2249; dof = 3; p-value = 2.917e-39; alpha = 0.05.

- Decision: reject H0 - cancellation rates differ by payment mode, so payment mode is a useful signal for the cancellation-risk model.

- Association is not causation: customers who choose cash on delivery may differ in other ways (order value, distance, commitment), so the test shows the two move together, not that payment mode causes cancellation.


### Test 4 - 95% confidence interval of mean delivery time

n = 9,568; x-bar = 53.9166 min; s = 14.5575 min; 95% CI = x-bar +/- 1.96 s / sqrt(n) = **[53.6249, 54.2083] minutes**.

- Interpretation: if we repeated this sampling many times, about 95% of the intervals built this way would contain the true mean delivery time; it is not a 95% probability that this particular interval holds it.

- Type I error (test 1): concluding that rain changes delivery time when in reality it does not, for example adding rain buffers to ETAs that make the app look slower for no reason.

- Type II error (test 1): concluding that rain makes no difference when it actually slows deliveries, so ETAs on rainy days are too optimistic and customers are let down.
