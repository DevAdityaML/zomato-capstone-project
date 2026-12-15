"""Part E task 6 (responsible AI) and the 'serving' summary of the Part E report.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes the serving, fairness, privacy, documentation and oversight sections of
reports/partE_serving_and_responsible_ai.md, and the two model cards docs/model_card_eta.md and
docs/model_card_cancel_risk.md (their metric tables come from this run). docs/decisions.md is written by hand.
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, precision_score, recall_score, root_mean_squared_error
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from mlops.parte import ORDER, REPORT, TITLE
from src.features import TARGET_CANCEL, TARGET_ETA
from src.reporting import Report, md_table, write_section

SEED = 42
COST_FN, COST_MESSAGE, COST_CALL = 120, 15, 60   # INR: missed cancellation; confirmation message; human support call
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
eta_pipe = joblib.load("models/eta_pipeline.joblib")
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
with open("models/cancel_threshold.json") as f:
    meta = json.load(f)
threshold = float(meta["threshold"])
eta_name = type(eta_pipe.steps[-1][1]).__name__
cancel_name = type(cancel_pipe.steps[-1][1]).__name__
prob = cancel_pipe.predict_proba(test)[:, 1]
flag = (prob >= threshold).astype(int)
y = test[TARGET_CANCEL].to_numpy()
eta_pred = eta_pipe.predict(test)
print(f"ETA model {eta_name}; cancel model {cancel_name}, threshold {threshold}")

# ====================================================================== serving summary (tasks 1-3)
srv = Report("serving")
srv.h("Serving, packaging and release gates (tasks 1-3)")
srv.p("`app/main.py` is a FastAPI service with GET /, /health, /info and POST /predict/eta, /predict/cancel-risk, "
      "/support/ask. Pydantic models validate every body (for example items at least 1, weather one of clear, rain, "
      "heavy_rain). Both saved pipelines are loaded once at start-up and start with "
      "`FunctionTransformer(build_features, kw_args={\"freq_counts\": ...})`, so serving runs the training feature "
      "code with the training-set restaurant counts frozen inside the pipeline, which rules out training-serving "
      "skew. `/support/ask` runs the Part D chain: content policy, two-level injection check, retrieval, similarity "
      "threshold and output guard.")
srv.p("`tests/api_checks.py` (exit status 0) shows the API's ETA and cancel probability equal the offline pipelines' "
      "output within 1e-9 on five complete test rows, a 422 for items = 0 and a refused injection. Packaging: pinned "
      "`requirements.txt`, `.gitignore`, `.dockerignore` and a slim `Dockerfile` (CPU-only torch, Uvicorn on "
      "0.0.0.0:8000); Docker was not available on the laptop, so the API was run with Uvicorn and /health answered "
      "`{\"status\": \"ok\"}`. `mlops/pipeline_gates.py` passed on the real data (exit 0) and blocked a copy with a "
      "constant `distance_km` (exit 1). All evidence is in `docs/verification_log.md`.")
write_section(REPORT, "serving", srv.body(), TITLE, ORDER)

# ====================================================================== (i) fairness per city
rows = []
for city, g in test.assign(p=prob, flag=flag).groupby("city"):
    yt, fl = g[TARGET_CANCEL].to_numpy(), g["flag"].to_numpy()
    pos, neg = int(yt.sum()), int((1 - yt).sum())
    rows.append({"city": city, "orders": len(g), "cancellations": pos, "flagged": int(fl.sum()),
                 "selection rate": fl.mean(), "true-positive rate": fl[yt == 1].mean() if pos else np.nan,
                 "false-positive rate": fl[yt == 0].mean() if neg else np.nan,
                 "precision": fl[yt == 1].sum() / fl.sum() if fl.sum() else np.nan})
fair = pd.DataFrame(rows)
dpd = fair["selection rate"].max() - fair["selection rate"].min()
eod = fair["true-positive rate"].max() - fair["true-positive rate"].min()
ratio = fair["selection rate"].min() / fair["selection rate"].max()
low_city = fair.loc[fair["selection rate"].idxmin(), "city"]
high_city = fair.loc[fair["selection rate"].idxmax(), "city"]
print("\nFairness per city:\n" + fair.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
print(f"demographic parity difference {dpd:.3f}; equal-opportunity difference {eod:.3f}; selection ratio {ratio:.3f}")

fr = Report("fairness")
fr.h("Responsible AI (task 6)")
fr.h("(i) Fairness of the cancel-risk flag across cities", 3)
fr.p(f"Test set, {cancel_name} at the saved threshold {threshold}. Selection rate = share of orders flagged; "
     f"true-positive rate = share of cancellations flagged; false-positive rate = share of completed orders flagged; "
     f"precision = share of flagged orders that were cancelled.")
fr.table(fair, decimals=3)
fr.table(pd.DataFrame([
    {"measure": "demographic parity difference (max - min selection rate)", "value": dpd},
    {"measure": "equal-opportunity difference (max - min true-positive rate)", "value": eod},
    {"measure": "selection ratio (lowest / highest selection rate)", "value": ratio},
    {"measure": "selection ratio below 0.80 (flagged)?", "value": "yes" if ratio < 0.8 else "no"}]), decimals=3)
fr.p(f"**Interpretation:** the selection rate runs from {fair['selection rate'].min():.1%} in {low_city} to "
     f"{fair['selection rate'].max():.1%} in {high_city} (ratio {ratio:.2f}, "
     f"{'below' if ratio < 0.8 else 'above'} the 0.80 rule of thumb). Each city has only "
     f"{fair['cancellations'].min()} to {fair['cancellations'].max()} cancellations in the test set: "
     f"one cancellation more or less moves a city's true-positive rate by {1 / fair['cancellations'].max():.0%} to "
     f"{1 / fair['cancellations'].min():.0%}, so the equal-opportunity difference of {eod:.2f} rests on a handful of "
     f"orders and cannot, on its own, prove or rule out a biased model. Selection-rate differences also partly reflect real differences in risk (distance, weather, "
     f"cash on delivery), not only the model. The honest conclusion is to keep measuring on more data before acting.")
fr.p("**Mitigation:** per-city thresholds chosen so that the true-positive rate is equal across cities (equal "
     "opportunity). **Trade-off:** the total cost rises slightly, because some cities then use a threshold away from "
     "the cost optimum, and using city to set thresholds treats customers differently by location, which must itself "
     "be justified and documented.")
write_section(REPORT, "fairness", fr.body(), TITLE, ORDER)

# ====================================================================== (ii) privacy table
DIRECT, QUASI, NON = "direct identifier", "quasi-identifier", "non-identifying"
PRIVACY = {
    "orders.csv": {"order_id": (QUASI, "record key; links an order to a customer through customer_id"),
                   "customer_id": (DIRECT, "points to one person"),
                   "restaurant_id": (QUASI, "with time and distance it narrows down where a person ordered"),
                   "order_ts": (QUASI, "exact time of a person's activity"),
                   "city": (QUASI, "location"), "items": (NON, "order size"),
                   "order_value_inr": (QUASI, "spending, identifying in combination"),
                   "distance_km": (QUASI, "with the restaurant it approximates a home location"),
                   "prep_time_min": (NON, "kitchen operations"), "rider_load": (NON, "fleet operations"),
                   "weather": (NON, "environment"), "payment_mode": (QUASI, "payment behaviour"),
                   "promo_used": (NON, "flag"), "delivery_time_min": (NON, "outcome"),
                   "cancelled": (NON, "outcome"), "refund_issued": (NON, "outcome")},
    "customers.csv": {"customer_id": (DIRECT, "points to one person"), "city": (QUASI, "location"),
                      "monthly_orders": (QUASI, "behavioural profile"),
                      "avg_order_value_inr": (QUASI, "spending profile"),
                      "promo_share": (QUASI, "behavioural profile"),
                      "late_night_share": (QUASI, "behavioural profile, sensitive habits")},
    "restaurants.csv": {"restaurant_id": (NON, "a business, not a person"), "cuisine": (NON, "business attribute"),
                        "rating": (NON, "business attribute"), "avg_prep_min": (NON, "business attribute"),
                        "price_tier": (NON, "business attribute")},
    "interactions.csv": {"user_id": (DIRECT, "points to one person"),
                         "restaurant_id": (QUASI, "a person's preferences in combination"),
                         "rating": (NON, "score")},
    "tickets.csv": {"ticket_id": (QUASI, "record key"),
                    "text": (DIRECT, "free text can contain names, phone numbers, e-mail addresses"),
                    "category": (NON, "label")},
    "anomaly_truth.csv": {"order_id": (QUASI, "record key linking to an order")},
    "help_center.json": {"doc_id": (NON, "policy key"), "text": (NON, "public policy text")},
    "golden_set.json": {"question": (NON, "synthetic evaluation question"), "expected_doc_id": (NON, "policy key")},
}
csv_cols = {f: list(pd.read_csv(f"data/{f}", nrows=1).columns) for f in PRIVACY if f.endswith(".csv")}
json_keys = {f: sorted({k for rec in json.load(open(f"data/{f}", encoding="utf-8")) for k in rec})
             for f in PRIVACY if f.endswith(".json")}
for f, cols in {**csv_cols, **json_keys}.items():
    assert sorted(cols) == sorted(PRIVACY[f]), f"privacy table out of date for {f}: {cols}"
priv = pd.DataFrame([{"file": f, "column / key": c, "class": cls, "reason": why}
                     for f, cols in PRIVACY.items() for c, (cls, why) in cols.items()])
counts = priv["class"].value_counts()
print(f"\nPrivacy table: {len(priv)} columns/keys in {len(PRIVACY)} files; " +
      ", ".join(f"{k} {v}" for k, v in counts.items()))

pv = Report("privacy")
pv.h("(ii) Privacy: classification of every column of every generated data file", 3)
pv.p(f"{len(priv)} columns and keys in the six CSV files and two JSON files (the script asserts that the table lists "
     f"exactly the columns in each file): " + ", ".join(f"{v} {k}" for k, v in counts.items()) + ".")
pv.table(priv)
pv.p("**Pseudonymisation** replaces an identifier with a token (for example a keyed hash) so the data can no longer be "
     "linked to a person without extra information that is kept separately. **Anonymisation** removes or generalises "
     "identifying information irreversibly, so that no one, holding any extra information, can re-identify a person.")
pv.p("**Decision for the prediction logs: store identifiers not at all.** Monitoring needs only the timestamp, model "
     "version, endpoint, prediction, confidence and latency - none of which needs to know who the customer is. "
     "Pseudonymised IDs would still be personal data (the key re-links them), would need key management and "
     "retention rules, and combined with timestamps could re-identify people. If a support case ever needs a link "
     "to an order, a separate access-controlled request-ID table with a short retention period is safer than putting "
     "IDs in every log line.")
write_section(REPORT, "privacy", pv.body(), TITLE, ORDER)

# ====================================================================== (iii) model cards (metric tables from this run)
os.makedirs("docs", exist_ok=True)


def by_segment(df, col, fn):
    return pd.DataFrame([{col: k, "orders": len(g), **fn(g)} for k, g in df.groupby(col, dropna=False)])


tt = test.assign(eta_pred=eta_pred, p=prob, flag=flag)
eta_overall = root_mean_squared_error(test[TARGET_ETA], eta_pred)
eta_base = root_mean_squared_error(test[TARGET_ETA], np.full(len(test), train[TARGET_ETA].mean()))
eta_city = by_segment(tt, "city", lambda g: {"RMSE (min)": root_mean_squared_error(g[TARGET_ETA], g["eta_pred"]),
                                             "mean error (min)": float((g["eta_pred"] - g[TARGET_ETA]).mean())})
eta_weather = by_segment(tt.fillna({"weather": "missing"}), "weather",
                         lambda g: {"RMSE (min)": root_mean_squared_error(g[TARGET_ETA], g["eta_pred"]),
                                    "mean error (min)": float((g["eta_pred"] - g[TARGET_ETA]).mean())})
pr_auc = average_precision_score(y, prob)
can_city = by_segment(tt, "city", lambda g: {
    "cancel rate": g[TARGET_CANCEL].mean(), "PR-AUC": average_precision_score(g[TARGET_CANCEL], g["p"]),
    "precision": precision_score(g[TARGET_CANCEL], g["flag"], zero_division=0),
    "recall": recall_score(g[TARGET_CANCEL], g["flag"], zero_division=0)})
can_pay = by_segment(tt, "payment_mode", lambda g: {
    "cancel rate": g[TARGET_CANCEL].mean(), "PR-AUC": average_precision_score(g[TARGET_CANCEL], g["p"]),
    "precision": precision_score(g[TARGET_CANCEL], g["flag"], zero_division=0),
    "recall": recall_score(g[TARGET_CANCEL], g["flag"], zero_division=0)})

card_eta = f"""# Model card - delivery-time (ETA) model

**Model:** `models/eta_pipeline.joblib` - scikit-learn pipeline: `build_features` -> imputation, scaling and
one-hot encoding -> {eta_name}. Built by `scripts/partB_eta_model.py`; served by `/predict/eta`.

## Intended use
Estimate the delivery time in minutes at the moment an order is placed, to show customers a promised time and to
plan rider dispatch. Not for judging riders or restaurants individually, and not for orders outside the five cities
and three weather types it was trained on.

## Training data
`data/train.csv`: {len(train):,} fictional orders (stratified 80 percent split, seed 42) from the course generator,
five Indian cities. Only inputs known when the order is placed are used (13 numeric and 5 categorical features);
`prep_time_min` and other post-order columns were excluded by the Part B leakage register.

## Metrics (test set, {len(test):,} orders)
Overall RMSE **{eta_overall:.3f} min** against **{eta_base:.3f} min** for always predicting the training mean
({1 - eta_overall / eta_base:.1%} lower).

By city:

{md_table(eta_city, 3)}

By weather:

{md_table(eta_weather, 3)}

## Limitations
- Trained on synthetic data; real deliveries have traffic, events and restaurant delays it has never seen.
- Errors grow with distance and in heavy rain; a single number hides that uncertainty (the API's confidence value
  falls with distance for this reason).
- Drift in distance or weather (see the drift tables) makes the estimates unreliable until retrained.

## Ethical considerations
An optimistic ETA shifts pressure onto riders to drive faster; the estimate should never be used as a rider
performance target. Systematic under-estimation in one city would mean worse service promises there, so the
per-city errors above are monitored.
"""
calib_note = ("Probabilities from a model trained with class re-weighting (scale_pos_weight) are not calibrated: "
              "read them as a ranking score, not as a literal chance of cancellation."
              if "XGB" in cancel_name else
              "Probabilities are a ranking score first; check calibration before reading them as a literal chance.")
card_can = f"""# Model card - cancellation-risk model

**Model:** `models/cancel_pipeline.joblib` - pipeline: `build_features` -> preprocessing -> {cancel_name}; decision
threshold **{threshold}** in `models/cancel_threshold.json`, chosen on out-of-fold training probabilities to minimise
expected cost (INR {meta['cost_fn_inr']} per missed cancellation, INR {meta['cost_fp_inr']} per unnecessary
confirmation). Built by `scripts/partB_cancel_risk.py`; served by `/predict/cancel-risk`.

## Intended use
Rank new orders by the risk of cancellation so the team can send a confirmation message or, for the highest risk, a
support call (see the oversight bands). It must never cancel an order, block a customer or change prices on its own.

## Training data
`data/train.csv`: {len(train):,} fictional orders, {train[TARGET_CANCEL].mean():.1%} cancelled (an imbalanced
target), same features as the ETA model.

## Metrics (test set, {len(test):,} orders, cancel rate {y.mean():.1%})
PR-AUC **{pr_auc:.3f}** (no-skill level {y.mean():.3f}); at the threshold: precision
**{precision_score(y, flag):.3f}**, recall **{recall_score(y, flag):.3f}**, {int(flag.sum())} orders flagged.

By city:

{md_table(can_city, 3)}

By payment mode:

{md_table(can_pay, 3)}

## Limitations
- {calib_note}
- Few cancellations per city (see the fairness table), so per-segment numbers are noisy.
- Synthetic data; real cancellation reasons (customer changed mind, restaurant closed) are richer.

## Ethical considerations
Cash on delivery is a strong signal of risk; acting on it could treat customers without digital payment worse.
Interventions are therefore limited to a reminder or a helpful call, never a refusal of service, and selection rates
by city are reviewed (fairness section of the Part E report).
"""
with open("docs/model_card_eta.md", "w", encoding="utf-8") as f:
    f.write(card_eta)
with open("docs/model_card_cancel_risk.md", "w", encoding="utf-8") as f:
    f.write(card_can)

dc = Report("documentation")
dc.h("(iii) Documentation", 3)
dc.p(f"`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (intended use, training data, metrics overall and "
     f"by city, weather and payment mode, limitations, ethical considerations; their metric tables are written by "
     f"this script) and `docs/decisions.md` (decision records with context, decision and consequence, plus a risk "
     f"register). Headline numbers: ETA test RMSE {eta_overall:.3f} min vs baseline {eta_base:.3f}; cancel-risk "
     f"PR-AUC {pr_auc:.3f} vs no-skill {y.mean():.3f}.")
write_section(REPORT, "documentation", dc.body(), TITLE, ORDER)

# ====================================================================== (iv) human-oversight bands from the cost sweep
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)       # the Part B Stage 2 folds
oof = cross_val_predict(clone(cancel_pipe), train, train[TARGET_CANCEL], cv=skf, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
ytr = train[TARGET_CANCEL].to_numpy()


def sweep_cost(fp_cost):
    costs = [(COST_FN * ((oof < t) & (ytr == 1)).sum() + fp_cost * ((oof >= t) & (ytr == 0)).sum()) / len(ytr) * 1000
             for t in grid]
    return float(grid[int(np.argmin(costs))])


t_call = max(sweep_cost(COST_CALL), threshold)
t_msg = threshold
print(f"\nOversight bands: message from {t_msg} (saved cost-optimal threshold, INR {COST_MESSAGE}), "
      f"call from {t_call} (cost sweep with INR {COST_CALL} per call)")
bands = [("low", f"p < {t_msg}", "no action", prob < t_msg, 0),
         ("medium", f"{t_msg} <= p < {t_call}", "proactive confirmation message", (prob >= t_msg) & (prob < t_call),
          COST_MESSAGE),
         ("high", f"p >= {t_call}", "human support call", prob >= t_call, COST_CALL)]
over = []
for name, rule, action, mask, unit in bands:
    n = int(mask.sum())
    over.append({"band": name, "rule": rule, "action": action, "orders per 1,000": n / len(test) * 1000,
                 "cancel rate in band": y[mask].mean() if n else np.nan,
                 "cancellations per 1,000": y[mask].sum() / len(test) * 1000,
                 "action cost per 1,000 orders (INR)": n / len(test) * 1000 * unit})
over = pd.DataFrame(over)
missed = over.loc[0, "cancellations per 1,000"] * COST_FN
print(over.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

ov = Report("oversight")
ov.h("(iv) Human oversight: cancel-risk bands", 3)
ov.p(f"The band edges come from the Part B Stage 2 cost sweep (out-of-fold training probabilities, the same 5 "
     f"stratified folds, thresholds 0.05 to 0.95). The medium band starts at the saved cost-optimal threshold "
     f"**{t_msg}** (INR {COST_FN} per missed cancellation against INR {COST_MESSAGE} per unnecessary message). The "
     f"high band starts where the same sweep is optimal when an intervention costs INR {COST_CALL}, the assumed cost "
     f"of a support agent's call: **{t_call}**. Counts are for the test set, scaled to 1,000 orders.")
ov.table(over, decimals=2)
ov.p(f"**Cost implication:** about INR {over['action cost per 1,000 orders (INR)'].sum():,.0f} of messages and calls "
     f"per 1,000 orders, while the cancellations left in the no-action band cost about INR {missed:,.0f} per 1,000 "
     f"orders if missed. Calls go only to the band where they pay for themselves, and the model never acts alone: "
     f"every high-band order reaches a person, who can also override the score.")
write_section(REPORT, "oversight", ov.body(), TITLE, ORDER)
print(f"\nServing, fairness, privacy, documentation and oversight sections written to {REPORT}; model cards in docs/")