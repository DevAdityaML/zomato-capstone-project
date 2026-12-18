"""Part B Stage 1: delivery-time (ETA) regression.

Run from the repository root:  PYTHONPATH=. python scripts/partB_eta_model.py
Reads data/train.csv and data/test.csv (Part A split). Writes reports/partB_eta_model.md,
experiments/experiment_log.csv and models/eta_pipeline.joblib.
Protocol: every choice (k, penalties, hyper-parameters, early stopping, final model) uses training data only
(cross-validation on the training set or the fixed ETA validation split). The test set is used once, at the end.
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED, TARGET_ETA, eta_validation_split,
                          file_sha256, make_pipeline, make_preprocessor, restaurant_freq_counts)
from src.reporting import Report

warnings.filterwarnings("ignore", message="Found unknown categories")
t0 = time.time()
for d in ["reports", "experiments", "models"]:
    os.makedirs(d, exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET_ETA], test[TARGET_ETA]
DATA_VERSION = file_sha256("data/train.csv", text=True)   # LF line endings, as stored in git
FREQ = restaurant_freq_counts(train)                 # computed once, on the training set only
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
tr80, val20 = eta_validation_split(train)            # the ONE ETA validation split
SCORING = "neg_root_mean_squared_error"

rep = Report("Part B Stage 1 - Delivery-time (ETA) regression model")
rep.p("All numbers are produced by `scripts/partB_eta_model.py`. Model choices use 5-fold cross-validation on the "
      "training set (shuffle, seed 42) or the fixed ETA validation split (80/20 of the training set, seed 42). "
      "The test set is used only for reporting figures and, once, for the FINAL row of the experiment log.")
rep.p(f"Training rows: {len(train):,}; test rows: {len(test):,}; ETA validation split: {len(tr80):,} fit / "
      f"{len(val20):,} validation. data_version (SHA-256 of data/train.csv with LF line endings, as stored in git): `{DATA_VERSION}`.")

runs = []  # experiment-log rows


def cv_rmse(pipe):
    """Mean and std of 5-fold CV RMSE on the full training set."""
    s = -cross_validate(pipe, train, y_train, cv=CV, scoring=SCORING, n_jobs=1)["test_score"]
    return float(s.mean()), float(s.std())


def val_rmse(pipe):
    """Fit on the 80% part of the training set, RMSE on the 20% ETA validation split."""
    pipe.fit(tr80, tr80[TARGET_ETA])
    return float(root_mean_squared_error(val20[TARGET_ETA], pipe.predict(val20)))


def log_run(run_id, model, params, cv_mean, cv_std, v_rmse, notes, pipe_factory=None, linear=None):
    runs.append({"run_id": run_id, "model": model, "data_version": DATA_VERSION,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": round(cv_mean, 4),
                 "cv_rmse_std": round(cv_std, 4), "val_rmse": round(v_rmse, 4), "test_rmse": "", "test_mae": "",
                 "test_r2": "", "notes": notes, "_factory": pipe_factory})
    print(f"{run_id:>4} {model:<22} cv_rmse {cv_mean:6.3f} +/- {cv_std:5.3f} | val_rmse {v_rmse:6.3f}")


# ====================================================================== Task 1: framing and baseline
baseline_pred = np.full(len(test), y_train.mean())
baseline_rmse = float(root_mean_squared_error(y_test, baseline_pred))
target_rmse = 0.7 * baseline_rmse
rep.h("1. Problem framing (task 1)")
rep.p("- **Business brief:** show customers a delivery time they can trust.\n"
      "- **ML problem:** supervised **regression**; target `delivery_time_min` (minutes from order to doorstep), "
      "predicted at the moment the order is placed.\n"
      "- **Success metric:** RMSE in minutes (penalises large misses, which hurt trust most); MAE and R-squared are "
      "reported alongside.\n"
      f"- **Baseline:** predict the training-set mean ({y_train.mean():.2f} min) for every order. "
      f"Baseline test RMSE = **{baseline_rmse:.3f} min** (reporting figure, not used for any choice).\n"
      f"- **Success criterion:** the final model must cut test RMSE by at least 30%, i.e. to at most "
      f"**{target_rmse:.3f} min**.")
log_run("R01", "baseline_mean", {"strategy": "mean"}, *cv_rmse(make_pipeline(DummyRegressor(), FREQ, True)),
        val_rmse(make_pipeline(DummyRegressor(), FREQ, True)), "predicts the training mean")

# ====================================================================== Task 2: features, rank, leakage register
lin_prep = make_pipeline(LinearRegression(), FREQ, True)[:-1].fit(train)
X_lin = lin_prep.transform(train)
X_lin = X_lin.toarray() if hasattr(X_lin, "toarray") else X_lin
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_lin)), X_lin])))
n_cols = X_lin.shape[1] + 1
assert rank == n_cols, "linear design matrix is rank-deficient"
full_prep = make_pipeline(LinearRegression(), FREQ, False)[:-1].fit(train)
X_full = full_prep.transform(train)
rank_full = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(X_full)), X_full])))
print(f"Linear design matrix rank {rank} = columns incl. intercept {n_cols} (full one-hot would give "
      f"rank {rank_full} of {X_full.shape[1] + 1})")
lin_names = list(lin_prep[-1].get_feature_names_out())

rep.h("2. Feature engineering and leakage register (task 2)")
rep.p("`src/features.py::build_features(df, freq_counts)` is the first step of every pipeline, as "
      "`FunctionTransformer(build_features, kw_args={\"freq_counts\": freq_counts})`. It (a) joins restaurants.csv "
      "(cuisine, rating, avg_prep_min, price_tier); (b) extracts the order hour and a peak flag for 19:00-21:59; "
      "(c) encodes the hour cyclically as sin and cos; (d) frequency-encodes restaurant_id from `freq_counts`, the "
      "number of training orders per restaurant (0 for an unseen id); (e) adds the interaction `distance_x_rain` "
      "(distance times a rain-or-heavy-rain indicator) and the binned feature `distance_band` (0-2, 2-5, 5+ km).")
rep.p("The frequency counts are computed once from the whole training set. They use no target value, so computing "
      "them on the training set before cross-validation leaks nothing about delivery time; they are frozen inside the "
      "pickled pipeline and never recomputed from new data.")
rep.p("Preprocessing after that step (a ColumnTransformer inside the same pipeline, fitted on training data only): "
      "numeric features -> median imputation + standard scaling; categorical features -> most-frequent imputation + "
      "one-hot encoding with unknown categories ignored. Linear-family models use `OneHotEncoder(drop=\"first\")`; "
      "tree models keep every dummy.")
rep.p(f"Numeric features ({len(NUMERIC_FEATURES)}): {', '.join(NUMERIC_FEATURES)}. "
      f"Categorical features ({len(CATEGORICAL_FEATURES)}): {', '.join(CATEGORICAL_FEATURES)}.")
rep.p(f"**Rank check (linear family):** design matrix with intercept has {n_cols} columns and rank **{rank}** "
      f"(full column rank). For comparison, keeping every dummy gives {X_full.shape[1] + 1} columns but rank only "
      f"{rank_full}, because each variable's dummies sum to 1 like the intercept.")
rep.p("**Leakage register** (columns of orders.csv excluded from the ETA feature set):")
rep.table(pd.DataFrame([
    {"column": "order_id", "decision": "excluded", "reason": "identifier; carries no information about delivery time"},
    {"column": "customer_id", "decision": "excluded", "reason": "identifier with ~1,800 values; would memorise customers rather than learn"},
    {"column": "delivery_time_min", "decision": "excluded (target)", "reason": "the value being predicted"},
    {"column": "cancelled", "decision": "excluded", "reason": "outcome known only after the order ends"},
    {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the order outcome; leaks it"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "Part A audit flag, a function of order_value_inr, which is already a feature"},
    {"column": "prep_time_min", "decision": "excluded",
     "reason": "actual kitchen time, measured after the food is ready; NOT known when the estimate is shown. "
               "The restaurant's average prep time (avg_prep_min from restaurants.csv) is known and is used instead"},
    {"column": "rider_load", "decision": "kept",
     "reason": "number of orders already assigned to the rider; the dispatch system knows it when the order is "
               "assigned and the estimate is shown"},
    {"column": "order_ts", "decision": "transformed", "reason": "raw timestamp not used; hour, peak flag and sin/cos derived from it"},
    {"column": "restaurant_id", "decision": "transformed", "reason": "raw id not used; frequency-encoded and joined to restaurant attributes"},
]))

# ====================================================================== Task 3: linear regression and kNN
lin_pipe = make_pipeline(LinearRegression(), FREQ, True)
log_run("R02", "linear_regression", {}, *cv_rmse(lin_pipe), val_rmse(make_pipeline(LinearRegression(), FREQ, True)),
        "ordinary least squares, drop-first one-hot")
lin_pipe.fit(train, y_train)
coefs = pd.Series(lin_pipe[-1].coef_, index=lin_names)
scaler = lin_pipe.named_steps["prep"].named_transformers_["num"].named_steps["scale"]
sd = pd.Series(scaler.scale_, index=[f"num__{c}" for c in NUMERIC_FEATURES])
ohe = lin_pipe.named_steps["prep"].named_transformers_["cat"].named_steps["onehot"]
baseline_cats = {c: cats[i] for c, cats, i in zip(CATEGORICAL_FEATURES, ohe.categories_, ohe.drop_idx_)}
top3 = coefs.abs().sort_values(ascending=False).head(3).index
coef_rows = []
for name in top3:
    if name.startswith("num__"):
        feat = name[5:]
        meaning = (f"+1 standard deviation ({sd[name]:.2f} units) of {feat} adds {coefs[name]:.2f} min; "
                   f"that is {coefs[name] / sd[name]:.2f} min per unit")
    else:
        var = next(c for c in CATEGORICAL_FEATURES if name.startswith(f"cat__{c}_"))
        level = name[len(f"cat__{var}_"):]
        meaning = (f"{var} = {level} is {coefs[name]:+.2f} min compared with the baseline category "
                   f"{var} = {baseline_cats[var]} (a difference, not an absolute effect)")
    coef_rows.append({"feature": name, "coefficient": float(coefs[name]), "meaning in minutes": meaning})

knn_grid = GridSearchCV(make_pipeline(KNeighborsRegressor(), FREQ, True),
                        {"model__n_neighbors": list(range(3, 32, 2))}, cv=CV, scoring=SCORING, n_jobs=-1)
knn_grid.fit(train, y_train)
knn_table = pd.DataFrame({"k": knn_grid.cv_results_["param_model__n_neighbors"].astype(int),
                          "mean CV RMSE": -knn_grid.cv_results_["mean_test_score"],
                          "std CV RMSE": knn_grid.cv_results_["std_test_score"]})
best_k = int(knn_grid.best_params_["model__n_neighbors"])
k_best_row = knn_table.loc[knn_table.k == best_k].iloc[0]
log_run("R03", "knn", {"n_neighbors": best_k}, float(k_best_row["mean CV RMSE"]), float(k_best_row["std CV RMSE"]),
        val_rmse(make_pipeline(KNeighborsRegressor(n_neighbors=best_k), FREQ, True)),
        "k chosen by 5-fold CV over odd k 3-31")

rep.h("3. Linear regression and k-nearest neighbours (task 3)")
rep.p("**Linear regression - three largest coefficients** (numeric features are standardised, so their raw "
      "coefficient is minutes per one standard deviation; the per-unit effect is also given):")
rep.table(pd.DataFrame(coef_rows))
rep.p("Baseline (dropped) categories: " + ", ".join(f"{k} = {v}" for k, v in baseline_cats.items()) + ".")
rep.p(f"**kNN: mean 5-fold CV RMSE per k** (features scaled; best k = **{best_k}**):")
rep.table(knn_table)

# ====================================================================== Task 4: regularisation
alpha_grid = list(np.logspace(-3, 2, 11))
reg_results = {}
for name, est, grid in [
    ("ridge", Ridge(), {"model__alpha": alpha_grid}),
    ("lasso", Lasso(max_iter=20000), {"model__alpha": alpha_grid}),
    ("elasticnet", ElasticNet(max_iter=20000), {"model__alpha": alpha_grid, "model__l1_ratio": [0.2, 0.5, 0.8]}),
]:
    gs = GridSearchCV(make_pipeline(est, FREQ, True), grid, cv=CV, scoring=SCORING, n_jobs=-1).fit(train, y_train)
    reg_results[name] = gs
    bi = gs.best_index_
    params = {k.replace("model__", ""): float(v) for k, v in gs.best_params_.items()}
    best_est = est.__class__(**params, **({"max_iter": 20000} if name != "ridge" else {}))
    log_run({"ridge": "R04", "lasso": "R05", "elasticnet": "R06"}[name], name, params,
            -gs.cv_results_["mean_test_score"][bi], gs.cv_results_["std_test_score"][bi],
            val_rmse(make_pipeline(best_est, FREQ, True)), "penalty chosen by 5-fold CV over a log grid")

rep.h("4. Regularisation: Ridge, Lasso, ElasticNet (task 4)")
rep.p(f"Penalty strength alpha searched over a logarithmic grid of {len(alpha_grid)} values from 0.001 to 100 "
      "(ElasticNet also over l1_ratio 0.2, 0.5, 0.8), each by 5-fold CV on the training set.")
grid_rows = []
for a_i, a in enumerate(alpha_grid):
    row = {"alpha": a}
    for name in ["ridge", "lasso"]:
        row[f"{name} CV RMSE"] = float(-reg_results[name].cv_results_["mean_test_score"][a_i])
    en = reg_results["elasticnet"].cv_results_
    mask = np.isclose(en["param_model__alpha"].astype(float), a)
    row["elasticnet best CV RMSE (over l1_ratio)"] = float(-en["mean_test_score"][mask].max())
    grid_rows.append(row)
rep.table(pd.DataFrame(grid_rows))
rep.p("Chosen: " + "; ".join(f"{n} {json.loads(r['params_json'])}" for n, r in
                               zip(["Ridge", "Lasso", "ElasticNet"], runs[3:6])) + ".")
lasso_model = reg_results["lasso"].best_estimator_
lasso_coef = pd.Series(lasso_model[-1].coef_, index=list(lasso_model[-2].get_feature_names_out()))
zeroed = list(lasso_coef[lasso_coef == 0].index)
ridge_coef = reg_results["ridge"].best_estimator_[-1].coef_
rep.p(f"**Lasso sets {len(zeroed)} of {len(lasso_coef)} coefficients exactly to zero:** "
      f"{', '.join(zeroed) if zeroed else 'none'}. A zeroed dummy means that category is no different from its "
      f"baseline category; a zeroed numeric feature adds nothing once the others are known. "
      f"Ridge sets {int((ridge_coef == 0).sum())} to zero.")
rep.p("Why: Lasso's L1 penalty (sum of absolute coefficients) has a corner at zero, so the optimum often sits exactly "
      "at zero for weak features; Ridge's L2 penalty (sum of squares) is smooth at zero and only shrinks coefficients "
      "towards zero without reaching it.")

# ====================================================================== Task 5: tree ensembles on the ETA validation split
rf_pipe = make_pipeline(RandomForestRegressor(n_estimators=200, min_samples_leaf=5, oob_score=True,
                                              n_jobs=-1, random_state=SEED), FREQ, False)
rf_pipe.fit(tr80, tr80[TARGET_ETA])
rf_oob_r2 = float(rf_pipe[-1].oob_score_)
rf_val_pred = rf_pipe.predict(val20)
rf_val_r2 = float(r2_score(val20[TARGET_ETA], rf_val_pred))
rf_val_rmse = float(root_mean_squared_error(val20[TARGET_ETA], rf_val_pred))
rf_test_r2 = float(r2_score(y_test, rf_pipe.predict(test)))  # reporting figure only
rf_params = {"n_estimators": 200, "min_samples_leaf": 5}
log_run("R07", "random_forest", rf_params,
        *cv_rmse(make_pipeline(RandomForestRegressor(**rf_params, n_jobs=-1, random_state=SEED), FREQ, False)),
        rf_val_rmse, f"OOB R2 {rf_oob_r2:.4f}")

# Importances of the random forest: impurity-based vs permutation (on the validation split, transformed features).
tree_names = list(rf_pipe[-2].get_feature_names_out())
imp_impurity = pd.Series(rf_pipe[-1].feature_importances_, index=tree_names).sort_values(ascending=False)
X_val_tree = rf_pipe[:-1].transform(val20)
perm = permutation_importance(rf_pipe[-1], X_val_tree, val20[TARGET_ETA], n_repeats=5, random_state=SEED,
                              scoring=SCORING, n_jobs=1)
imp_perm = pd.Series(perm.importances_mean, index=tree_names).sort_values(ascending=False)

# XGBoost with early stopping on the SAME ETA validation split (never inside cross-validation).
xgb_prep = make_preprocessor(linear=False)
from src.features import build_features  # noqa: E402  (explicit: the same function the pipeline uses)
F_tr80, F_val = build_features(tr80, FREQ), build_features(val20, FREQ)
Xtr = xgb_prep.fit_transform(F_tr80)
Xva = xgb_prep.transform(F_val)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, eval_metric="rmse", random_state=SEED, n_jobs=-1)
xgb_es.fit(Xtr, tr80[TARGET_ETA], eval_set=[(Xva, val20[TARGET_ETA])], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_es_rmse = float(root_mean_squared_error(val20[TARGET_ETA], xgb_es.predict(Xva)))
xgb_params = {"n_estimators": best_iter + 1, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.8,
              "colsample_bytree": 0.8}
log_run("R08", "xgboost_early_stopped", xgb_params,
        *cv_rmse(make_pipeline(XGBRegressor(**xgb_params, random_state=SEED, n_jobs=-1), FREQ, False)),
        xgb_es_rmse, f"early stopping on ETA validation split; best iteration {best_iter}; CV refits use "
                     f"n_estimators={best_iter + 1} with no early stopping")

rep.h("5. Tree ensembles (task 5)")
rep.p(f"ETA validation split: `train_test_split(train, test_size=0.2, random_state=42)` defined once in "
      f"`src/features.py::eta_validation_split` and reused for every val_rmse, this comparison and XGBoost early stopping.")
rep.table(pd.DataFrame([
    {"random forest (200 trees, min_samples_leaf 5)": "out-of-bag R-squared (80% part)", "value": f"{rf_oob_r2:.4f}"},
    {"random forest (200 trees, min_samples_leaf 5)": "R-squared on the 20% ETA validation split", "value": f"{rf_val_r2:.4f}"},
    {"random forest (200 trees, min_samples_leaf 5)": "R-squared on the test set (reporting figure)", "value": f"{rf_test_r2:.4f}"},
]))
rep.p(f"The out-of-bag and validation R-squared agree closely (difference {abs(rf_oob_r2 - rf_val_r2):.4f}): each "
      "tree's out-of-bag rows act as a built-in held-out set, so OOB is an honest estimate without spending data.")
rep.p(f"**XGBoost with early stopping:** up to 2,000 trees, learning rate 0.05, stopping after 50 rounds without "
      f"improvement on the ETA validation split. **Best iteration: {best_iter}** (validation RMSE {xgb_es_rmse:.3f}).")
rep.p("**Random forest - top five features by two methods:**")
rep.table(pd.DataFrame({"rank": range(1, 6),
                        "impurity-based": imp_impurity.index[:5], "impurity importance": imp_impurity.values[:5],
                        "permutation (validation split)": imp_perm.index[:5],
                        "RMSE increase when shuffled (min)": imp_perm.values[:5]}))
same_top5 = list(imp_impurity.index[:5]) == list(imp_perm.index[:5])
rep.p(("Here both methods give the same top five in the same order. " if same_top5 else
       "The two rankings differ here. ") + "They can disagree because impurity importance is measured on the training data and favours features with many "
      "possible split points (continuous or high-cardinality), while permutation importance measures how much the "
      "validation error rises when one feature is shuffled; correlated features (distance_km, distance_x_rain, "
      "distance_band) also share credit differently under the two methods.")

# ====================================================================== Task 6: tuning (grid + random search)
rf_grid = GridSearchCV(make_pipeline(RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=SEED), FREQ, False),
                       {"model__max_depth": [None, 12], "model__min_samples_leaf": [5, 15]},
                       cv=CV, scoring=SCORING, n_jobs=1).fit(train, y_train)
for i, params in enumerate(rf_grid.cv_results_["params"]):
    p = {k.replace("model__", ""): v for k, v in params.items()}
    p["n_estimators"] = 150
    log_run(f"R{9 + i:02d}", "random_forest_grid", p, -rf_grid.cv_results_["mean_test_score"][i],
            rf_grid.cv_results_["std_test_score"][i],
            val_rmse(make_pipeline(RandomForestRegressor(**p, n_jobs=-1, random_state=SEED), FREQ, False)),
            "exhaustive grid search, 4 configurations")

xgb_rs = RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), FREQ, False),
    {"model__n_estimators": randint(100, 700), "model__max_depth": randint(2, 7),
     "model__learning_rate": loguniform(0.01, 0.3), "model__subsample": uniform(0.6, 0.4),
     "model__colsample_bytree": uniform(0.6, 0.4), "model__min_child_weight": randint(1, 10)},
    n_iter=20, cv=CV, scoring=SCORING, random_state=SEED, n_jobs=-1).fit(train, y_train)
order = np.argsort(-xgb_rs.cv_results_["mean_test_score"])[:3]
for j, i in enumerate(order):
    p = {k.replace("model__", ""): (float(v) if isinstance(v, (float, np.floating)) else int(v))
         for k, v in xgb_rs.cv_results_["params"][i].items()}
    log_run(f"R{13 + j:02d}", "xgboost_random_search", p, -xgb_rs.cv_results_["mean_test_score"][i],
            xgb_rs.cv_results_["std_test_score"][i],
            val_rmse(make_pipeline(XGBRegressor(**p, random_state=SEED, n_jobs=-1), FREQ, False)),
            f"randomised search, 20 sampled configurations; rank {j + 1} of 20")

# Choose the final model by mean CV RMSE (training data only), excluding the baseline.
FACTORIES = {
    "linear_regression": lambda p: (LinearRegression(), True),
    "knn": lambda p: (KNeighborsRegressor(**p), True),
    "ridge": lambda p: (Ridge(**p), True),
    "lasso": lambda p: (Lasso(**p, max_iter=20000), True),
    "elasticnet": lambda p: (ElasticNet(**p, max_iter=20000), True),
    "random_forest": lambda p: (RandomForestRegressor(**p, n_jobs=-1, random_state=SEED), False),
    "random_forest_grid": lambda p: (RandomForestRegressor(**p, n_jobs=-1, random_state=SEED), False),
    "xgboost_early_stopped": lambda p: (XGBRegressor(**p, random_state=SEED, n_jobs=-1), False),
    "xgboost_random_search": lambda p: (XGBRegressor(**p, random_state=SEED, n_jobs=-1), False),
}
candidates = [r for r in runs if r["model"] != "baseline_mean"]
chosen = min(candidates, key=lambda r: r["cv_rmse_mean"])
chosen_params = json.loads(chosen["params_json"])
est, is_linear = FACTORIES[chosen["model"]](chosen_params)
final_pipe = make_pipeline(est, FREQ, is_linear).fit(train, y_train)   # refit on the whole training set
test_pred = final_pipe.predict(test)                                    # the single use of the test set
final_rmse = float(root_mean_squared_error(y_test, test_pred))
final_mae = float(mean_absolute_error(y_test, test_pred))
final_r2 = float(r2_score(y_test, test_pred))
runs.append({"run_id": "FINAL", "model": chosen["model"], "data_version": DATA_VERSION,
             "params_json": chosen["params_json"], "cv_rmse_mean": chosen["cv_rmse_mean"],
             "cv_rmse_std": chosen["cv_rmse_std"], "val_rmse": chosen["val_rmse"],
             "test_rmse": round(final_rmse, 4), "test_mae": round(final_mae, 4), "test_r2": round(final_r2, 4),
             "notes": f"chosen by lowest mean CV RMSE (run {chosen['run_id']}); val_rmse from the 80% fit before "
                      f"refit on the whole training set; test set evaluated once"})
log = pd.DataFrame(runs).drop(columns="_factory")
log.to_csv("experiments/experiment_log.csv", index=False)
reduction = 1 - final_rmse / baseline_rmse
meets = final_rmse <= target_rmse
print(f"FINAL {chosen['model']} test RMSE {final_rmse:.3f} vs baseline {baseline_rmse:.3f} "
      f"({reduction:.1%} reduction; target 30%: {'MET' if meets else 'NOT MET'})")

rep.h("6. Validation protocol, tuning and experiment log (task 6)")
rep.p("Protocol: (1) 5-fold CV on the training set ranks every configuration; (2) the ETA validation split gives a "
      "second, single-split check (val_rmse) and is the only data used for early stopping; (3) the configuration "
      "with the lowest mean CV RMSE is refit on the whole training set; (4) the test set is evaluated once for that "
      "model (FINAL row).")
rep.p("Tuning: **exhaustive grid search** over the random forest (max_depth in {None, 12} x min_samples_leaf in "
      "{5, 15}, 4 configurations x 5 folds) and **randomised search** over XGBoost (20 sampled configurations of "
      "n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight). No estimator inside "
      "cross-validation or a search uses early stopping.")
rep.p(f"`experiments/experiment_log.csv` ({len(log)} rows, {len(log) - 1} runs + FINAL):")
rep.table(log[["run_id", "model", "cv_rmse_mean", "cv_rmse_std", "val_rmse", "test_rmse", "test_mae", "test_r2"]])
rep.p(f"**Chosen model: {chosen['model']}** (run {chosen['run_id']}, parameters `{chosen['params_json']}`).")
rep.p(f"**Result:** test RMSE **{final_rmse:.3f} min** vs baseline {baseline_rmse:.3f} min = **{reduction:.1%} "
      f"reduction**; the 30% target (RMSE at most {target_rmse:.3f}) is **{'met' if meets else 'NOT met'}**. "
      f"Test MAE {final_mae:.3f} min, test R-squared {final_r2:.4f}.")

# ====================================================================== Task 7: residual and segment analysis
res = y_test - test_pred
seg = pd.DataFrame({"city": test["city"], "distance_km": test["distance_km"], "resid": res})
by_city = seg.groupby("city").agg(orders=("resid", "size"),
                                  rmse=("resid", lambda r: float(np.sqrt((r ** 2).mean()))),
                                  resid_mean=("resid", "mean"), resid_std=("resid", "std")).reset_index()
bands = pd.cut(seg["distance_km"], bins=[0, 2, 5, np.inf], labels=["short (0-2 km]", "medium (2-5 km]", "long (> 5 km)"])
seg["band"] = bands.astype(object).where(bands.notna(), "distance missing")
band_order = ["short (0-2 km]", "medium (2-5 km]", "long (> 5 km)", "distance missing"]
by_band = (seg.groupby("band").agg(orders=("resid", "size"),
                                   rmse=("resid", lambda r: float(np.sqrt((r ** 2).mean()))),
                                   resid_mean=("resid", "mean"), resid_std=("resid", "std"))
           .reindex(band_order).reset_index())
n_missing = int(seg["distance_km"].isna().sum())
stds = by_band.set_index("band").loc[band_order[:3], "resid_std"]
widening = bool(stds.is_monotonic_increasing)
worst = by_band.loc[by_band["rmse"].idxmax(), "band"]

rep.h("7. Residual and segment analysis on the test set (task 7)")
rep.p(f"Residual = actual minus predicted. Mean {res.mean():.3f} min, standard deviation {res.std():.3f} min "
      f"(a mean near 0 means no systematic over- or under-estimation).")
rep.p("**RMSE by city:**")
rep.table(by_city)
rep.p(f"**RMSE by distance band** (cut points 2 km and 5 km; the {n_missing} test orders with missing distance_km "
      f"fall in no band and are reported separately):")
rep.table(by_band)
rep.p(("The spread of errors **widens with distance**" if widening else "The spread of errors does **not** grow "
       "steadily with distance") + f": residual standard deviation {stds.iloc[0]:.2f} (short), {stds.iloc[1]:.2f} "
      f"(medium), {stds.iloc[2]:.2f} (long) minutes. " +
      ("So a single number is less trustworthy for far orders: the app should show a range that widens with "
       "distance (for example 40-50 min instead of 45 min)." if widening else
       "So one error margin can be shown for all distances."))
rep.p(f"**In business language:** a typical estimate is off by about **{final_mae:.1f} minutes** (MAE), and "
      f"two-thirds of orders land within roughly +/-{res.std():.0f} minutes of the estimate.")
rep.p(f"**Limitations:** the model is least reliable for **{worst}** orders, where RMSE is highest. It also cannot "
      f"see events after the order is placed (actual kitchen time, traffic, the rider's other drops), so it gives "
      f"an expected time, not a guarantee.")

# ====================================================================== Task 8: artefact
MODEL_PATH = "models/eta_pipeline.joblib"
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_bytes = os.path.getsize(MODEL_PATH)
size_mb = size_bytes / 1e6
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
model_hash = file_sha256(MODEL_PATH)
reloaded = joblib.load(MODEL_PATH)
sample = test.head(5)
sample_pred = reloaded.predict(sample)
assert np.allclose(sample_pred, final_pipe.predict(sample))
assert reloaded.steps[0][0] == "features"
print(f"Saved {MODEL_PATH} ({size_bytes / 1024:.1f} KB = {size_mb:.4f} MB), sha256 {model_hash}")

rep.h("8. Saved artefact (task 8)")
rep.p(f"- File: `{MODEL_PATH}` (joblib, compress=3), size **{size_bytes / 1024:.1f} KB ({size_mb:.4f} MB)** (limit 25 MB).\n"
      f"- SHA-256: `{model_hash}`\n"
      f"- Pipeline steps: {' -> '.join(name for name, _ in reloaded.steps)} (build_features is the first step).\n"
      "- Reloaded and used to predict five rows of data/test.csv:")
rep.table(pd.DataFrame({"order_id": sample["order_id"].astype(str), "actual (min)": sample[TARGET_ETA],
                        "predicted (min)": sample_pred}), decimals=2)
rep.p("**Security:** a joblib/pickle file can run arbitrary code when loaded, so a model file must never be loaded "
      "from an untrusted source; check its SHA-256 against the value above before loading.")

rep.save("reports/partB_eta_model.md")
print(f"Report written to reports/partB_eta_model.md ({time.time() - t0:.0f} s)")