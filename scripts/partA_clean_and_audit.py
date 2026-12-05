"""Part A: clean, assert, split, flag outliers, impute, merge, NumPy check, EDA and hypothesis tests.

Run from the repository root:  PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv
and reports/partA_data_audit.md.
Every statistic after the split is computed on the TRAINING set only.
"""
import os

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, TS_MAX, TS_MIN, WEATHERS, clean_orders, flag_outliers,
                          impute_train_test, load_raw, run_assertions)
from src.reporting import Report

SEED = 42
ALPHA = 0.05
os.makedirs("reports", exist_ok=True)
rep = Report("Part A - Data foundation and statistical audit")
rep.p("All numbers in this report are produced by `scripts/partA_clean_and_audit.py`. "
      "The split into training and test sets happens right after cleaning; every fence, median, mode, "
      "skewness, correlation and test statistic below is computed on the **training set only**. "
      "The test set is only transformed with values learned from the training set.")

# ---------------------------------------------------------------- Task 2: cleaning log
raw = load_raw()
clean, log = clean_orders(raw)
rep.h("1. Cleaning-step log (task 2)")
rep.p("Missing cells = total missing cells across distance_km, prep_time_min, rider_load and weather.")
log_df = pd.DataFrame(log)

# ---------------------------------------------------------------- Task 3: assertions
run_assertions(clean)
print(f"Assertions passed. Cleaned row count: {len(clean):,}")

# ---------------------------------------------------------------- Task 4: split, outliers, imputation
train, test = train_test_split(clean, test_size=0.2, stratify=clean["cancelled"], random_state=SEED)
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
train, test, fences, out_counts = flag_outliers(train, test)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_i, test_i, fill_values = impute_train_test(train, test)
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)

# Append the outlier and imputation steps to the same log table.
log_df = pd.concat([log_df, pd.DataFrame([
    {"step": f"5. flag value outliers (train fences) - flagged train {out_counts['train']}, test {out_counts['test']}",
     "rows": len(train) + len(test), "missing_cells": int(train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum()
                                                          + test[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())},
    {"step": "6. impute with train medians / train mode (train + test)",
     "rows": len(train_i) + len(test_i), "missing_cells": int(train_i.isna().sum().sum() + test_i.isna().sum().sum())},
])], ignore_index=True)
rep.table(log_df)
rep.p(f"Rows only change at step 1 (400 exact duplicates removed) and step 4 (40 impossible rows removed). "
      f"The missing count rises by 240 at step 2, where the text `NA` in weather becomes a true missing value. "
      f"Steps 5 and 6 run after the 80/20 split, so their row count is train + test.")

rep.h("2. Assertion checks (task 3)")
rep.p(f"`run_assertions` in `src/cleaning.py` passed: no duplicate rows; city has exactly {', '.join(CITIES)}; "
      f"items >= 1; distance_km > 0 wherever present; every order_ts parsed and inside "
      f"{TS_MIN:%Y-%m-%d %H:%M} to {TS_MAX:%Y-%m-%d %H:%M}; order_value_inr numeric.")
rep.p(f"**Cleaned row count: {len(clean):,}** (reference run: 11,960).")

rep.h("3. Split, outlier flags and imputation (task 4)")
rep.p(f"Split: 80/20, `random_state=42`, stratified on `cancelled`. "
      f"Training rows: {len(train):,} (cancel rate {train.cancelled.mean():.4f}); "
      f"test rows: {len(test):,} (cancel rate {test.cancelled.mean():.4f}).")
rep.table(pd.DataFrame([
    {"item": "Q1 of order_value_inr (train)", "value": f"{fences['q1']:,.2f}"},
    {"item": "Q3 of order_value_inr (train)", "value": f"{fences['q3']:,.2f}"},
    {"item": "IQR (train)", "value": f"{fences['iqr']:,.2f}"},
    {"item": "lower fence Q1 - 1.5 IQR", "value": f"{fences['low']:,.2f}"},
    {"item": "upper fence Q3 + 1.5 IQR", "value": f"{fences['high']:,.2f}"},
    {"item": "rows flagged in train", "value": str(out_counts["train"])},
    {"item": "rows flagged in test", "value": str(out_counts["test"])},
]))
rep.p("Flagged rows are kept (not removed or capped): the extreme baskets are needed for anomaly detection in Part C.")
rep.table(pd.DataFrame([{"column": k, "fill value (learned on train)": v,
                         "statistic": "mode" if k == "weather" else "median"} for k, v in fill_values.items()]), decimals=2)
rep.p("After imputation both sets have zero missing values (asserted). `data/train.csv` and `data/test.csv` keep "
      "their missing values because the Part B pipelines impute inside cross-validation.")
print(f"Outliers flagged - train: {out_counts['train']}, test: {out_counts['test']}")

# ---------------------------------------------------------------- Task 5: merge and groupby tables
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv").drop(columns=["city"])  # avoid a duplicate city column
merged = train_i.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] == "left_only").sum() == 0, "unmatched restaurant_id"
assert (merged["_merge_customer"] == "left_only").sum() == 0, "unmatched customer_id"
assert len(merged) == len(train_i)

city_weather = (merged.groupby(["city", "weather"])
                .agg(mean_delivery_min=("delivery_time_min", "mean"),
                     orders=("order_id", "count"),
                     cancel_rate=("cancelled", "mean"))
                .reindex(pd.MultiIndex.from_product([CITIES, WEATHERS], names=["city", "weather"])))
late_pct = (merged.assign(late=merged["delivery_time_min"] > 60)
            .groupby("city")["late"].mean().mul(100).reindex(CITIES).rename("pct_over_60_min"))

rep.h("4. Merge and grouped tables (task 5)")
rep.p(f"Training set ({len(train_i):,} rows) left-joined to restaurants.csv (indicator `_merge_restaurant`) and "
      f"customers.csv (indicator `_merge_customer`, customers.city dropped first). "
      f"Unmatched rows: restaurant 0, customer 0 (asserted).")
rep.p("**(a) Mean delivery time, order count and cancellation rate by city and weather (training set)**")
rep.table(city_weather.reset_index())
rep.p("**(b) Share of orders with delivery_time_min above 60, by city (training set)**")
rep.table(late_pct.reset_index())

# ---------------------------------------------------------------- Task 6: NumPy exercise
dt = train_i["delivery_time_min"].to_numpy(dtype=float)
city_arr = train_i["city"].to_numpy(dtype=str)
weather_arr = train_i["weather"].to_numpy(dtype=str)
city_names = np.array(CITIES)
weather_names = np.array(WEATHERS)
city_mask = city_arr[None, :] == city_names[:, None]          # shape (5, N)
weather_mask = weather_arr[None, :] == weather_names[:, None]  # shape (3, N)
np_late_pct = (city_mask & (dt > 60)[None, :]).sum(axis=1) / city_mask.sum(axis=1) * 100
cw_mask = city_mask[:, None, :] & weather_mask[None, :, :]      # shape (5, 3, N)
np_matrix = (cw_mask * dt[None, None, :]).sum(axis=2) / cw_mask.sum(axis=2)

pd_matrix = city_weather["mean_delivery_min"].to_numpy().reshape(5, 3)
diff_pct = float(np.max(np.abs(np_late_pct - late_pct.to_numpy())))
diff_mat = float(np.max(np.abs(np_matrix - pd_matrix)))
assert diff_pct < 1e-6 and diff_mat < 1e-6
print(f"NumPy vs pandas max abs difference - per-city %: {diff_pct:.2e}, 5x3 matrix: {diff_mat:.2e}")

rep.h("5. NumPy re-computation (task 6)")
rep.p("Boolean masks of shape (5, N) for city and (3, N) for weather are combined by broadcasting into a (5, 3, N) "
      "mask; sums over axis 2 give totals and counts. No Python loop runs over rows.")
rep.table(pd.DataFrame(np_matrix, index=pd.Index(CITIES, name="city (rows) / weather (cols)"),
                       columns=WEATHERS), index=True)
rep.p(f"Maximum absolute difference from pandas: per-city percentage {diff_pct:.2e}; 5x3 matrix {diff_mat:.2e} "
      f"(both asserted below 1e-6).")

# ---------------------------------------------------------------- Task 7: EDA on training set
rep.h("6. Exploratory analysis on the training set (task 7)")
skew_rows = []
for c in ["delivery_time_min", "order_value_inr"]:
    skew_rows.append({"column": c, "skewness (raw)": float(stats.skew(train[c])),
                      "skewness after log1p": float(stats.skew(np.log1p(train[c])))})
skew_df = pd.DataFrame(skew_rows)
rep.p("**Skewness** (scipy.stats.skew, training set):")
rep.table(skew_df)

num_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train[num_cols + ["delivery_time_min"]].corr()["delivery_time_min"].drop("delivery_time_min")
top3 = corr.abs().sort_values(ascending=False).head(3).index
rep.p("**Three features most correlated with delivery_time_min** (Pearson, training set, pairwise complete rows; "
      "outcome columns cancelled and refund_issued and identifiers excluded):")
rep.table(pd.DataFrame({"feature": top3, "pearson_r": corr[top3].values}))

# Data-quality table: counted on the de-duplicated raw data, before standardisation.
dedup = raw.drop_duplicates().reset_index(drop=True)
items_zero = int((dedup["items"] == 0).sum())
neg_dist = int((dedup["distance_km"] < 0).sum())
nan_cells = int(dedup[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().sum().sum())
text_na = int((dedup["weather"] == "NA").sum())
day_first = int(dedup["order_ts"].astype(str).str.match(r"^\d{2}/\d{2}/\d{4}").sum())
city_bad = int((~dedup["city"].isin(CITIES)).sum())
value_text = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
outside = int((~clean["order_ts"].between(TS_MIN, TS_MAX)).sum())
future = int((clean["order_ts"] > pd.Timestamp("2026-12-01")).sum())
dq = pd.DataFrame([
    {"dimension": "accuracy", "defect found": "items equal to 0; negative distance_km (-1.0)",
     "rows affected": f"{items_zero} + {neg_dist} = {items_zero + neg_dist}", "fixed by": "cleaning step 4 (rows removed)"},
    {"dimension": "completeness", "defect found": "empty cells in distance_km, prep_time_min, rider_load; weather stored as text NA",
     "rows affected": f"{nan_cells} empty cells + {text_na} text NA", "fixed by": "cleaning step 2 (NA -> missing); imputed after split (task 4)"},
    {"dimension": "consistency", "defect found": "two date formats; city case, spaces and 'Bangalore'; order value stored as 'INR 1,240'",
     "rows affected": f"{day_first} day-first dates; {city_bad} city variants; {value_text} text values",
     "fixed by": "cleaning step 2 (city) and step 3 (dates, values)"},
    {"dimension": "timeliness", "defect found": "timestamps outside 2026-01-01..2026-04-30 or after the sprint start",
     "rows affected": f"none found, {outside + future} rows", "fixed by": "no fix needed; checked by assertion (task 3)"},
])
rep.p("**Data-quality table** (counts on the raw file after exact duplicates are removed; the 400 exact duplicates "
      "themselves were removed by cleaning step 1):")
rep.table(dq)

# ---------------------------------------------------------------- Task 8: hypothesis tests (imputed training set)
rep.h("7. Hypothesis tests on the imputed training set (task 8), alpha = 0.05")
rng_state = SEED
clear = train_i.loc[train_i.weather == "clear", "delivery_time_min"].sample(500, random_state=rng_state)
rain = train_i.loc[train_i.weather == "rain", "delivery_time_min"].sample(500, random_state=rng_state)
sw_clear = stats.shapiro(clear)
sw_rain = stats.shapiro(rain)
both_normal = sw_clear.pvalue > ALPHA and sw_rain.pvalue > ALPHA

rep.h("Test 1 - clear vs rain delivery time", 3)
rep.table(pd.DataFrame([
    {"sample (500 rows, random_state=42)": "clear", "Shapiro-Wilk W": f"{sw_clear.statistic:.6f}", "p-value": f"{sw_clear.pvalue:.3e}",
     "looks normal at 0.05?": "yes" if sw_clear.pvalue > ALPHA else "no", "mean (min)": f"{clear.mean():.2f}"},
    {"sample (500 rows, random_state=42)": "rain", "Shapiro-Wilk W": f"{sw_rain.statistic:.6f}", "p-value": f"{sw_rain.pvalue:.3e}",
     "looks normal at 0.05?": "yes" if sw_rain.pvalue > ALPHA else "no", "mean (min)": f"{rain.mean():.2f}"},
]))
if both_normal:
    t1 = stats.ttest_ind(clear, rain, equal_var=False)
    t1_name = "Welch two-sample t-test"
    choice = "Both samples pass the Shapiro-Wilk check, so a two-sample t-test (Welch, no equal-variance assumption) is used."
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    t1_name = "Mann-Whitney U test"
    choice = ("At least one sample fails the Shapiro-Wilk check (p < 0.05), so the t-test's normality assumption is "
              "doubtful and the rank-based Mann-Whitney U test is used instead.")
rep.p(choice)
rep.p(f"- H0: delivery time has the same distribution (location) in clear and rain weather.\n"
      f"- H1: delivery time differs between clear and rain weather (two-sided).\n"
      f"- Test: {t1_name}; statistic = {t1.statistic:.4f}; p-value = {t1.pvalue:.3e}; alpha = 0.05.")
rep.p("- Decision: " + (f"reject H0 - orders in rain take longer to deliver (sample means {rain.mean():.1f} vs "
                        f"{clear.mean():.1f} min), so the ETA shown to customers should account for rain."
                        if t1.pvalue < ALPHA else
                        "fail to reject H0 - we found no evidence that rain changes delivery time."))

rep.h("Test 2 - delivery time across the five cities", 3)
groups = [train_i.loc[train_i.city == c, "delivery_time_min"] for c in CITIES]
if both_normal:
    t2 = stats.f_oneway(*groups)
    t2_name = "one-way ANOVA"
else:
    t2 = stats.kruskal(*groups)
    t2_name = "Kruskal-Wallis H test (normality failed in test 1, so ANOVA is not used)"
rep.table(pd.DataFrame({"city": CITIES, "orders": [len(g) for g in groups],
                        "mean delivery (min)": [g.mean() for g in groups],
                        "median delivery (min)": [g.median() for g in groups]}), decimals=2)
rep.p(f"- H0: delivery time has the same distribution in all five cities.\n"
      f"- H1: at least one city differs.\n"
      f"- Test: {t2_name}; statistic = {t2.statistic:.4f}; p-value = {t2.pvalue:.4f}; alpha = 0.05.")
rep.p("- Decision: " + ("reject H0 - at least one city has systematically different delivery times, so city-level "
                        "operations (rider supply, ETA calibration) should be reviewed per city."
                        if t2.pvalue < ALPHA else
                        "fail to reject H0 - we found no evidence that delivery times differ between cities, so one "
                        "ETA model can serve all five cities without a city-specific adjustment."))

rep.h("Test 3 - payment mode vs cancellation (chi-square test of independence)", 3)
observed = pd.crosstab(train_i["payment_mode"], train_i["cancelled"])
chi2, p_chi, dof, expected = stats.chi2_contingency(observed)
expected_df = pd.DataFrame(expected, index=observed.index, columns=observed.columns)
rep.p("Observed frequencies (rows: payment_mode; columns: cancelled = 0, 1):")
rep.table(observed.rename(columns=str), index=True, decimals=0)
rep.p("Expected frequencies under independence:")
rep.table(expected_df.rename(columns=str), index=True, decimals=2)
rep.p(f"Cancellation rate by payment mode: " +
      ", ".join(f"{k} {v:.3f}" for k, v in train_i.groupby('payment_mode')['cancelled'].mean().items()) + ".")
rep.p(f"- H0: payment mode and cancellation are independent.\n"
      f"- H1: payment mode and cancellation are associated.\n"
      f"- Test: chi-square test of independence; chi2 = {chi2:.4f}; dof = {dof}; p-value = {p_chi:.3e}; alpha = 0.05.")
rep.p("- Decision: " + ("reject H0 - cancellation rates differ by payment mode, so payment mode is a useful signal "
                        "for the cancellation-risk model." if p_chi < ALPHA else
                        "fail to reject H0 - no evidence that payment mode is linked to cancellation."))
rep.p("- Association is not causation: customers who choose cash on delivery may differ in other ways "
      "(order value, distance, commitment), so the test shows the two move together, not that payment mode causes cancellation.")

rep.h("Test 4 - 95% confidence interval of mean delivery time", 3)
x = train_i["delivery_time_min"]
n, xbar, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
rep.p(f"n = {n:,}; x-bar = {xbar:.4f} min; s = {s:.4f} min; 95% CI = x-bar +/- 1.96 s / sqrt(n) = "
      f"**[{xbar - half:.4f}, {xbar + half:.4f}] minutes**.")
rep.p("- Interpretation: if we repeated this sampling many times, about 95% of the intervals built this way would "
      "contain the true mean delivery time; it is not a 95% probability that this particular interval holds it.")
rep.p("- Type I error (test 1): concluding that rain changes delivery time when in reality it does not, "
      "for example adding rain buffers to ETAs that make the app look slower for no reason.")
rep.p("- Type II error (test 1): concluding that rain makes no difference when it actually slows deliveries, "
      "so ETAs on rainy days are too optimistic and customers are let down.")

rep.save("reports/partA_data_audit.md")
print(f"Cleaned row count: {len(clean):,} | train {len(train):,} | test {len(test):,} | report written to reports/partA_data_audit.md")