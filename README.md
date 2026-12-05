# Zomato Order Intelligence Platform

One reproducible repository that builds a food-delivery order-intelligence system end to end: a cleaned and audited
order dataset, a delivery-time (ETA) regression model, a cancellation-risk classifier with a neural-network challenger,
customer segmentation, anomaly detection and a restaurant recommender, a retrieval-augmented support assistant with
guardrails, and a served, monitored API. All data is synthetic, produced by `data/generate_data.py` (seed 2026);
no real Zomato data, policy or system is involved.

## Repository layout

```
README.md  requirements.txt  Dockerfile  .dockerignore  .gitignore
data/         generate_data.py, every generated file, train/test splits (Part A), oos_questions.json (Part D)
src/          importable modules: cleaning.py, features.py, reporting.py, ...
scripts/      one runnable script per Part / Stage (partA_*.py ... partE_*.py)
reports/      one Markdown report per Part / Stage
experiments/  experiment_log.csv
models/       saved pipelines, threshold and network weights
prompts/      prompt templates for the support assistant
app/          FastAPI service (main.py)
guardrails/   input_guard.py, output_guard.py
mlops/        pipeline_gates.py, monitoring.py, drift.py
tests/        api_checks.py
docs/         verification_log.md, model cards, decisions.md
```

## Environment

- Python 3.12, CPU only. Install with `pip install -r requirements.txt`.
- Every script is run from the repository root with `PYTHONPATH=.` so that `import src` resolves.
  - Linux / macOS / Git Bash: `PYTHONPATH=. python scripts/<name>.py`
  - Windows PowerShell: `$env:PYTHONPATH="."; python scripts/<name>.py`

## Reproduction commands (in order)

| # | Command | One-line result it prints |
|---|---|---|
| 1 | `python data/generate_data.py` | `orders.csv rows: 12400 \| unique order_id: 12000 \| duplicates: 400` (plus two more self-report lines) |
| 2 | `PYTHONPATH=. python scripts/partA_clean_and_audit.py` | `Cleaned row count: 11,960 \| train 9,568 \| test 2,392 \| report written to reports/partA_data_audit.md` |

(Later Parts are added to this table as they are built.)

## Data dictionary

### orders.csv (raw, deliberately dirty; 12,400 rows)

| Column | Type (after cleaning) | Meaning |
|---|---|---|
| order_id | integer | Order identifier (12,000 unique values; 400 rows are exact duplicates) |
| customer_id | integer | Joins to `customers.csv` |
| restaurant_id | integer | Joins to `restaurants.csv` |
| order_ts | datetime | Order time; raw text in two formats, `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM` |
| city | text | Bengaluru, Mumbai, Delhi, Hyderabad or Pune; raw has mixed case, stray spaces and the spelling "Bangalore" |
| items | integer | Number of items in the basket (raw has 25 impossible zeros) |
| order_value_inr | float | Basket value in Indian Rupees; some raw rows are text such as `INR 1,240` |
| distance_km | float | Restaurant-to-customer distance in km (raw has missing values and 15 negative values) |
| prep_time_min | float | Kitchen preparation time in minutes (has missing values) |
| rider_load | float | Orders already assigned to the rider (has missing values) |
| weather | text | clear, rain or heavy_rain; raw stores some missing values as the text `NA` |
| payment_mode | text | upi, card, cod (cash on delivery) or wallet |
| promo_used | 0/1 | Whether a promo code was applied |
| delivery_time_min | float | Delivery time in minutes; target of Part B Stage 1 (ETA) |
| cancelled | 0/1 | Whether the order was cancelled; target of Part B Stage 2 (about 6.5% positive) |
| refund_issued | 0/1 | Whether a refund was issued; recorded after the order outcome, so it leaks the target |

### Other files

| File | Contents |
|---|---|
| restaurants.csv | 240 restaurants: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1 to 3) |
| customers.csv | 1,800 customers: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (used in Part C) |
| interactions.csv | 19,694 ratings (user_id, restaurant_id, rating 1 to 5) from a separate panel; user_id is not customer_id |
| tickets.csv | 600 support tickets: ticket_id, text, category (six categories) |
| help_center.json | 18 policy documents: doc_id, text |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket; used only to score Part C detectors |
| train.csv / test.csv | Part A 80/20 split of the cleaned orders (stratified on cancelled, seed 42) with `is_value_outlier`; missing values kept |
| train_imputed.csv / test_imputed.csv | Same split with missing values filled using training-set medians and mode |