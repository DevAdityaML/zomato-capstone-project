"""Part B Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:  PYTHONPATH=. python scripts/partB_cancel_risk.py
Reads data/train.csv and data/test.csv (Part A split). Writes reports/partB_cancel_risk.md,
models/cancel_pipeline.joblib and models/cancel_threshold.json.
Protocol: every choice (approach, pruning, threshold) uses training data only (stratified 5-fold CV or
out-of-fold predictions). The test set is only used to report figures after each choice has been made.
"""
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import (CATEGORICAL_FEATURES, NUMERIC_FEATURES, SEED, TARGET_CANCEL, build_features,
                          file_sha256, make_pipeline, make_preprocessor, restaurant_freq_counts)
from src.reporting import Report

warnings.filterwarnings("ignore", message="Found unknown categories")
t0 = time.time()
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

COST_FN, COST_FP = 120, 15          # INR: missed cancellation (wasted dispatch) / unnecessary confirmation call
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y_train, y_test = train[TARGET_CANCEL].astype(int), test[TARGET_CANCEL].astype(int)
FREQ = restaurant_freq_counts(train)
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)   # the same folds for every approach
SPW = float((y_train == 0).sum() / (y_train == 1).sum())             # negative-to-positive ratio

rep = Report("Part B Stage 2 - Cancellation-risk classifier for a rare event")
rep.p("All numbers are produced by `scripts/partB_cancel_risk.py`. Features are the leak-free Stage 1 set built by "
      "`src/features.py::build_features` (drop-first one-hot for logistic regression, full one-hot for trees). Every "
      "choice uses stratified 5-fold CV on the training set (shuffle, seed 42) or out-of-fold predictions; the test "
      "set only reports figures after each choice.")


def cost_per_1000(y, pred):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return (COST_FN * fn + COST_FP * fp) / len(y) * 1000


def cm_table(y, pred):
    cm = confusion_matrix(y, pred, labels=[0, 1])
    return pd.DataFrame({"": ["actual 0 (completed)", "actual 1 (cancelled)"],
                         "predicted 0": [int(cm[0, 0]), int(cm[1, 0])],
                         "predicted 1": [int(cm[0, 1]), int(cm[1, 1])]})


# ====================================================================== Task 9: framing and imbalance
counts = pd.DataFrame({"set": ["train", "test"],
                       "completed (0)": [int((y_train == 0).sum()), int((y_test == 0).sum())],
                       "cancelled (1)": [int((y_train == 1).sum()), int((y_test == 1).sum())],
                       "positive rate": [float(y_train.mean()), float(y_test.mean())]})
dummy = DummyClassifier(strategy="most_frequent").fit(train, y_train)
dummy_acc = float(accuracy_score(y_test, dummy.predict(test)))
no_skill_pr = float(y_test.mean())
print(f"Positives train {int(y_train.sum())} / test {int(y_test.sum())}; dummy accuracy {dummy_acc:.4f}; "
      f"no-skill PR-AUC {no_skill_pr:.4f}")

rep.h("1. Framing and imbalance diagnostics (task 9)")
rep.p("**Positive class:** `cancelled = 1` (the order is cancelled). The model predicts it at order time so "
      "operations can confirm shaky orders proactively.")
rep.table(counts)
rep.p(f"- Accuracy of a 'never cancelled' dummy classifier on the test set: **{dummy_acc:.4f}**.\n"
      f"- Precision-recall AUC of a no-skill classifier = the test positive rate = **{no_skill_pr:.4f}**.")
rep.p("Accuracy is a poor headline metric because the dummy already scores about 93% while catching no "
      "cancellation at all; ROC-AUC is also flattering here, because its false-positive rate is divided by the huge "
      "number of completed orders, so many false alarms barely move it. Precision-recall AUC focuses only on the rare "
      "positive class (how many flags are real and how many cancellations are caught), and its no-skill level equals "
      "the positive rate, so it shows real progress honestly.")

# ====================================================================== Task 10: leakage demonstration
LEAK_COLS = ["refund_issued", "delivery_time_min"]


def leaky_features(df, freq_counts):
    out = build_features(df, freq_counts)
    for c in LEAK_COLS:
        out[c] = df[c].values
    return out


leak_pre = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
     NUMERIC_FEATURES + LEAK_COLS),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False))]),
     CATEGORICAL_FEATURES)])
leak_pipe = Pipeline([("features", FunctionTransformer(leaky_features, kw_args={"freq_counts": FREQ})),
                      ("prep", leak_pre), ("model", LogisticRegression(max_iter=2000))]).fit(train, y_train)
leak_auc = float(roc_auc_score(y_test, leak_pipe.predict_proba(test)[:, 1]))
clean_lr_auc_preview = float(roc_auc_score(
    y_test, make_pipeline(LogisticRegression(max_iter=2000), FREQ, True).fit(train, y_train).predict_proba(test)[:, 1]))
print(f"Leakage demo: ROC-AUC with refund_issued + delivery_time_min = {leak_auc:.4f} "
      f"(leak-free {clean_lr_auc_preview:.4f})")

rep.h("2. Leakage audit with evidence (task 10)")
rep.p(f"A plain logistic regression trained **with** `refund_issued` and `delivery_time_min` reaches test ROC-AUC "
      f"**{leak_auc:.4f}** (reporting figure). The same model without them reaches {clean_lr_auc_preview:.4f}.")
rep.p("Why they are unavailable at order time: `refund_issued` is recorded after the order's outcome (every cancelled "
      "order gets a refund, so it almost restates the label); `delivery_time_min` only exists once the food has been "
      "delivered, which is after the moment we must predict. A model that uses them looks excellent offline and is "
      "useless in production, so both are removed and the leak-free feature set is used for everything below.")
rep.p("**Leakage register for the cancellation model** (adds to the Stage 1 register; the availability decisions for "
      "prep_time_min and rider_load are unchanged):")
rep.table(pd.DataFrame([
    {"column": "cancelled", "decision": "excluded (target)", "reason": "the value being predicted"},
    {"column": "refund_issued", "decision": "excluded", "reason": "recorded after the outcome; near-copy of the label (demo AUC above)"},
    {"column": "delivery_time_min", "decision": "excluded (new for this model)", "reason": "known only after delivery, which is after order time"},
    {"column": "order_id, customer_id", "decision": "excluded", "reason": "identifiers"},
    {"column": "is_value_outlier", "decision": "excluded", "reason": "audit flag derived from order_value_inr, already a feature"},
    {"column": "prep_time_min", "decision": "excluded (same as Stage 1)", "reason": "actual kitchen time is measured after cooking; avg_prep_min is used instead"},
    {"column": "rider_load", "decision": "kept (same as Stage 1)", "reason": "orders already assigned to the rider are known to dispatch when the order is placed"},
]))

# ====================================================================== Task 11: logistic regression
lr_pipe = make_pipeline(LogisticRegression(max_iter=2000), FREQ, True).fit(train, y_train)
lr_prob = lr_pipe.predict_proba(test)[:, 1]
lr_pred = lr_pipe.predict(test)
tn, fp, fn, tp = confusion_matrix(y_test, lr_pred, labels=[0, 1]).ravel()
p_hand = tp / (tp + fp) if (tp + fp) else 0.0
r_hand = tp / (tp + fn)
f1_hand = 2 * p_hand * r_hand / (p_hand + r_hand) if (p_hand + r_hand) else 0.0
p_lib = precision_score(y_test, lr_pred, zero_division=0)
r_lib = recall_score(y_test, lr_pred)
f1_lib = f1_score(y_test, lr_pred)
assert abs(p_hand - p_lib) < 1e-12 and abs(r_hand - r_lib) < 1e-12 and abs(f1_hand - f1_lib) < 1e-12
print(f"LR default @0.5: TP {tp} FP {fp} FN {fn} TN {tn}; precision {p_lib:.4f} recall {r_lib:.4f} F1 {f1_lib:.4f} "
      f"(hand-computed values match)")

lrw_pipe = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced"), FREQ, True).fit(train, y_train)
lrw_pred = lrw_pipe.predict(test)
sample5 = test.head(5)

rep.h("3. Logistic regression (task 11)")
rep.p("**Default settings, threshold 0.5 (test set):**")
rep.table(cm_table(y_test, lr_pred))
rep.p("Five test orders: the model outputs a probability; `predict` turns it into a class by comparing with 0.5.")
rep.table(pd.DataFrame({"order_id": sample5["order_id"].astype(str), "actual": y_test.head(5).values,
                        "P(cancel)": lr_pipe.predict_proba(sample5)[:, 1],
                        "predicted class (P >= 0.5)": lr_pipe.predict(sample5)}))
rep.p("Hand check from the confusion-matrix cells (asserted equal to scikit-learn within 1e-12):")
rep.table(pd.DataFrame([
    {"metric": "precision = TP / (TP + FP)", "by hand": f"{tp} / ({tp} + {fp}) = {p_hand:.6f}", "library": f"{p_lib:.6f}"},
    {"metric": "recall = TP / (TP + FN)", "by hand": f"{tp} / ({tp} + {fn}) = {r_hand:.6f}", "library": f"{r_lib:.6f}"},
    {"metric": "F1 = 2PR / (P + R)", "by hand": f"{f1_hand:.6f}", "library": f"{f1_lib:.6f}"},
]))
rep.p("At 0.5 the default model is cautious: predicted probabilities rarely exceed 0.5 for a 6.5% event, so it flags "
      "few orders and misses most cancellations (low recall).")
rep.p("**With class weights inversely proportional to class frequency** (`class_weight=\"balanced\"`, threshold 0.5):")
rep.table(cm_table(y_test, lrw_pred))
rep.table(pd.DataFrame([
    {"model": "LR default", "precision": p_lib, "recall": r_lib, "F1": f1_lib},
    {"model": "LR class-weighted", "precision": precision_score(y_test, lrw_pred, zero_division=0),
     "recall": recall_score(y_test, lrw_pred), "F1": f1_score(y_test, lrw_pred)},
]))
rep.p("Weighting makes each cancellation count about 14 times more in the loss, so the model flags far more orders: "
      "recall rises sharply while precision falls.")

# ====================================================================== Task 12: five approaches, stratified CV
APPROACHES = {
    "(a) logistic regression, default": make_pipeline(LogisticRegression(max_iter=2000), FREQ, True),
    "(b) logistic regression, class weights": make_pipeline(
        LogisticRegression(max_iter=2000, class_weight="balanced"), FREQ, True),
    "(c) logistic regression + SMOTE (training folds only)": ImbPipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": FREQ})),
        ("prep", make_preprocessor(linear=True)),
        ("smote", SMOTE(random_state=SEED)),
        ("model", LogisticRegression(max_iter=2000))]),
    "(d) random forest, class weights": make_pipeline(
        RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1,
                               random_state=SEED), FREQ, False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(
        XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      scale_pos_weight=SPW, eval_metric="logloss", random_state=SEED, n_jobs=-1), FREQ, False),
}
SCORES = {"precision": "precision", "recall": "recall", "f1": "f1", "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, pipe in APPROACHES.items():
    cv = cross_validate(pipe, train, y_train, cv=SKF, scoring=SCORES, n_jobs=1)
    cv_rows.append({"approach": name, "precision": cv["test_precision"].mean(), "recall": cv["test_recall"].mean(),
                    "F1": cv["test_f1"].mean(), "PR-AUC": cv["test_pr_auc"].mean(),
                    "PR-AUC fold std": cv["test_pr_auc"].std(), "ROC-AUC": cv["test_roc_auc"].mean()})
    print(f"  {name:<55} PR-AUC {cv['test_pr_auc'].mean():.4f} +/- {cv['test_pr_auc'].std():.4f}")
cv_df = pd.DataFrame(cv_rows).sort_values("PR-AUC", ascending=False).reset_index(drop=True)
best_name = cv_df.loc[0, "approach"]
gap = cv_df.loc[0, "PR-AUC"] - cv_df.loc[1, "PR-AUC"]
near_tie = gap < max(cv_df.loc[0, "PR-AUC fold std"], cv_df.loc[1, "PR-AUC fold std"])
print(f"Best approach by mean CV PR-AUC: {best_name} (gap to second {gap:.4f}; near-tie: {near_tie})")

rep.h("4. Resampling inside the validation loop: five approaches (task 12)")
rep.p(f"Stratified 5-fold CV on the training set (`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`), the "
      f"same folds for every approach. XGBoost uses `scale_pos_weight = {SPW:.3f}` (training negatives / positives). "
      f"SMOTE runs inside an `imblearn.pipeline.Pipeline` with steps "
      f"`{' -> '.join(APPROACHES[list(APPROACHES)[2]].named_steps)}`: during cross-validation the sampler is fitted "
      f"and applied only when the pipeline is fitted on a training fold; when the pipeline predicts on the validation "
      f"fold (or the test set) the sampler is skipped, so those rows are never oversampled.")
rep.p("Mean cross-validated metrics (precision, recall and F1 at threshold 0.5), sorted by PR-AUC:")
rep.table(cv_df)
rep.p(f"**Chosen by the stated criterion (highest mean CV PR-AUC): {best_name}.** "
      + (f"The gap to the second-best approach ({cv_df.loc[1, 'approach']}) is {gap:.4f}, smaller than one fold "
         f"standard deviation, so this is a **near-tie**: the data cannot really separate the two, and the choice "
         f"follows the rule rather than a clear win. Every approach whose mean lies within one fold standard deviation "
         f"of the best is effectively tied: " + ", ".join(cv_df.loc[cv_df["PR-AUC"] >= cv_df.loc[0, "PR-AUC"] - cv_df.loc[0, "PR-AUC fold std"], "approach"]) + "."
         if near_tie else
         f"The gap to the second-best approach is {gap:.4f}, larger than one fold standard deviation."))

# ====================================================================== Task 13: interpretable tree and pruning
tree_pre = make_preprocessor(linear=False)
F_train, F_test = build_features(train, FREQ), build_features(test, FREQ)
Xtr_tree = tree_pre.fit_transform(F_train)
Xte_tree = tree_pre.transform(F_test)
tree_names = list(tree_pre.get_feature_names_out())
full_tree = DecisionTreeClassifier(criterion="gini", random_state=SEED).fit(Xtr_tree, y_train)
pruned_tree = DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=50,
                                     random_state=SEED).fit(Xtr_tree, y_train)


def pr_auc_pair(model):
    return (float(average_precision_score(y_train, model.predict_proba(Xtr_tree)[:, 1])),
            float(average_precision_score(y_test, model.predict_proba(Xte_tree)[:, 1])))


full_tr, full_te = pr_auc_pair(full_tree)
pr_tr, pr_te = pr_auc_pair(pruned_tree)
p1 = float(y_train.mean())
gini_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
gini_lib = float(pruned_tree.tree_.impurity[0])
assert abs(gini_hand - gini_lib) < 1e-9
print(f"Tree PR-AUC train/test: unpruned {full_tr:.4f}/{full_te:.4f}, pruned {pr_tr:.4f}/{pr_te:.4f}; "
      f"root Gini by hand {gini_hand:.9f} = library {gini_lib:.9f}")

rep.h("5. Interpretable tree and pruning (task 13)")
rep.table(pd.DataFrame([
    {"decision tree (Gini)": "unpruned (no depth limit)", "depth": full_tree.get_depth(), "leaves": full_tree.get_n_leaves(),
     "train PR-AUC": full_tr, "test PR-AUC": full_te, "train - test gap": full_tr - full_te},
    {"decision tree (Gini)": "pruned (max_depth 4, min_samples_leaf 50)", "depth": pruned_tree.get_depth(),
     "leaves": pruned_tree.get_n_leaves(), "train PR-AUC": pr_tr, "test PR-AUC": pr_te, "train - test gap": pr_tr - pr_te},
]))
rep.p(f"The unpruned tree memorises the training set (train PR-AUC {full_tr:.3f}) but generalises poorly "
      f"(test {full_te:.3f}); pruning shrinks the gap from {full_tr - full_te:.3f} to {pr_tr - pr_te:.3f} and "
      f"{'improves' if pr_te > full_te else 'changes'} the test PR-AUC, trading memorisation for rules that hold on new orders.")
rep.p(f"**Root-node Gini impurity by hand:** p(cancelled) = {int(y_train.sum())} / {len(y_train)} = {p1:.6f}; "
      f"Gini = 1 - (p1^2 + p0^2) = 1 - ({p1:.6f}^2 + {1 - p1:.6f}^2) = **{gini_hand:.9f}**; library root impurity "
      f"= {gini_lib:.9f} (asserted equal within 1e-9).")
rep.p("**Pruned tree rules** (`export_text`, depth 4, `show_weights=True`; thresholds are on scaled numeric features or "
      "0/1 dummies; each leaf shows [completed, cancelled] training orders, so even leaves whose majority class is 0 "
      "reveal where cancellations concentrate):")
rep.p("```\n" + export_text(pruned_tree, feature_names=tree_names, max_depth=4, decimals=3, show_weights=True) + "```")

# ====================================================================== Task 14: threshold tuning by business cost
best_pipe = APPROACHES[best_name]
oof_prob = cross_val_predict(best_pipe, train, y_train, cv=SKF, method="predict_proba", n_jobs=1)[:, 1]
thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
sweep = pd.DataFrame({"threshold": thresholds,
                      "cost_per_1000": [cost_per_1000(y_train, (oof_prob >= t).astype(int)) for t in thresholds]})
best_t = float(sweep.loc[sweep["cost_per_1000"].idxmin(), "threshold"])
always_flag = COST_FP * (1 - y_train.mean()) * 1000
never_flag = COST_FN * y_train.mean() * 1000

final_pipe = best_pipe.fit(train, y_train)          # refit the chosen approach on the whole training set
test_prob = final_pipe.predict_proba(test)[:, 1]


def at_threshold(t):
    pred = (test_prob >= t).astype(int)
    return {"threshold": t, "cost per 1,000 orders (INR)": cost_per_1000(y_test, pred),
            "recall": recall_score(y_test, pred), "precision": precision_score(y_test, pred, zero_division=0),
            "orders flagged": int(pred.sum())}


res_best, res_05 = at_threshold(best_t), at_threshold(0.5)
test_pr_auc = float(average_precision_score(y_test, test_prob))
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": best_t, "model": best_name, "cost_fn_inr": COST_FN, "cost_fp_inr": COST_FP,
               "chosen_on": "out-of-fold training probabilities, stratified 5-fold CV, seed 42",
               "oof_cost_per_1000": float(sweep["cost_per_1000"].min())}, f, indent=2)
print(f"Cost-optimal threshold {best_t:.2f} (OOF cost {sweep['cost_per_1000'].min():.1f} INR/1000). Test cost: "
      f"{res_best['cost per 1,000 orders (INR)']:.1f} at {best_t:.2f} vs {res_05['cost per 1,000 orders (INR)']:.1f} at 0.50")

rep.h("6. Threshold tuning by business cost (task 14)")
rep.p(f"Expected cost = (INR {COST_FN} x false negatives + INR {COST_FP} x false positives) / orders x 1,000. "
      f"Out-of-fold probabilities of the chosen approach ({best_name}) on the training set, same stratified folds, "
      f"thresholds 0.05 to 0.95 in steps of 0.01.")
show = sweep[sweep["threshold"].isin(np.round(np.arange(0.05, 0.951, 0.05), 2)) | (sweep["threshold"] == best_t)]
rep.p("Cost curve (every 0.05, plus the minimum):")
rep.table(show.drop_duplicates(), decimals=2)
rep.p(f"**Chosen threshold: {best_t:.2f}** (lowest out-of-fold cost, INR {sweep['cost_per_1000'].min():.1f} per 1,000 "
      f"orders). For reference, flagging every order would cost about INR {always_flag:.0f} and flagging none about "
      f"INR {never_flag:.0f} per 1,000 orders. Saved to `models/cancel_threshold.json`.")
rep.p("**Applied unchanged to the test set** (chosen model refit on the whole training set):")
rep.table(pd.DataFrame([res_best, res_05]), decimals=4)
rep.p(f"Confusion matrix at {best_t:.2f}:")
rep.table(cm_table(y_test, (test_prob >= best_t).astype(int)))
rep.p("Confusion matrix at 0.50:")
rep.table(cm_table(y_test, (test_prob >= 0.5).astype(int)))
rep.p(f"Test PR-AUC of the chosen model: {test_pr_auc:.4f} (no-skill {no_skill_pr:.4f}). A missed cancellation costs "
      f"8 times a confirmation call, so the cost-optimal threshold sits well below 0.5: it accepts more calls to "
      f"avoid wasted dispatches.")

# ====================================================================== Task 15: SHAP explanation
xgb_name = "(e) XGBoost, scale_pos_weight"
xgb_pipe = final_pipe if best_name == xgb_name else APPROACHES[xgb_name].fit(train, y_train)
xgb_model = xgb_pipe.named_steps["model"]
X_test_x = xgb_pipe[:-1].transform(test)
x_names = list(xgb_pipe.named_steps["prep"].get_feature_names_out())
explainer = shap.TreeExplainer(xgb_model)
shap_vals = explainer.shap_values(X_test_x)
base = float(np.atleast_1d(explainer.expected_value)[0])
margin = xgb_model.predict(X_test_x, output_margin=True)
global_imp = pd.Series(np.abs(shap_vals).mean(axis=0), index=x_names).sort_values(ascending=False)

x_prob = xgb_pipe.predict_proba(test)[:, 1]
order_idx = np.argsort(x_prob)
picks = {"highest predicted risk": int(order_idx[-1]),
         "near the median": int(order_idx[len(order_idx) // 2]),
         "lowest predicted risk": int(order_idx[0])}
shap_rows, sentences = [], []
for label, i in picks.items():
    total = base + shap_vals[i].sum()
    assert abs(total - margin[i]) < 1e-4, f"SHAP additivity failed for {label}"
    top = pd.Series(shap_vals[i], index=x_names).abs().sort_values(ascending=False).index[:3]
    contribs = "; ".join(f"{f} {shap_vals[i][x_names.index(f)]:+.3f}" for f in top)
    row = test.iloc[i]
    shap_rows.append({"order": label, "order_id": str(row["order_id"]), "P(cancel)": float(x_prob[i]),
                      "base value (log-odds)": base, "top-3 SHAP contributions (log-odds)": contribs,
                      "base + sum(SHAP)": float(total), "model margin": float(margin[i])})
    sentences.append((label, row, F_test.iloc[i], top, shap_vals[i], x_names))
print(f"SHAP additivity holds for all three orders (|base + sum - margin| < 1e-4); top feature: {global_imp.index[0]}")

rep.h("7. Explanation with SHAP (task 15)")
rep.p(f"SHAP TreeExplainer on the XGBoost model ({'the chosen model' if best_name == xgb_name else 'fitted for this task; it is not the chosen model'}), "
      f"computed on the {len(test):,} preprocessed test orders. Values are in log-odds (XGBoost's raw margin).")
rep.p("**Global importance: five features with the highest mean |SHAP|:**")
rep.table(pd.DataFrame({"rank": range(1, 6), "feature": global_imp.index[:5], "mean |SHAP|": global_imp.values[:5]}))
rep.p("**Three test orders** (additivity asserted: base value + sum of SHAP values = `predict(X, output_margin=True)` "
      "within 1e-4):")
rep.table(pd.DataFrame(shap_rows))


def describe(label, row, feats, top, sv, names):
    parts = []
    for f in top:
        v = sv[names.index(f)]
        direction = "raises" if v > 0 else "lowers"
        raw = f.split("__", 1)[1]
        if raw.startswith("payment_mode_"):
            what = f"payment by {raw.replace('payment_mode_', '')}"
        elif raw.startswith("weather_"):
            what = f"{raw.replace('weather_', '').replace('_', ' ')} weather"
        elif raw in feats.index and pd.notna(feats[raw]):
            val = feats[raw]
            what = f"{raw.replace('_', ' ')} of {val:.2f}" if isinstance(val, float) else f"{raw.replace('_', ' ')} of {val}"
        else:
            what = raw.replace("_", " ")
        parts.append(f"{what} {direction} the risk")
    return f"- **{label}** (order {row['order_id']}): " + "; ".join(parts) + "."


rep.p("In plain language for an operations manager:")
for s in sentences:
    rep.p(describe(*s))

# ====================================================================== Task 16: save
MODEL_PATH = "models/cancel_pipeline.joblib"
joblib.dump(final_pipe, MODEL_PATH, compress=3)
size_kb = os.path.getsize(MODEL_PATH) / 1024
assert size_kb / 1024 < 25
assert final_pipe.steps[0][0] == "features"
reloaded = joblib.load(MODEL_PATH)
assert np.allclose(reloaded.predict_proba(test.head(5))[:, 1], final_pipe.predict_proba(test.head(5))[:, 1])
model_hash = file_sha256(MODEL_PATH)
print(f"Saved {MODEL_PATH} ({size_kb:.1f} KB) and models/cancel_threshold.json (threshold {best_t:.2f})")

rep.h("8. Saved artefacts (task 16)")
rep.p(f"- `{MODEL_PATH}`: {best_name}, refit on the whole training set; steps "
      f"{' -> '.join(n for n, _ in final_pipe.steps)} (build_features first); {size_kb:.1f} KB; SHA-256 `{model_hash}`.\n"
      f"- `models/cancel_threshold.json`: threshold {best_t:.2f}, chosen on out-of-fold training probabilities.\n"
      f"- A model file must never be loaded from an untrusted source (joblib can run code on load); verify the hash first.")

rep.save("reports/partB_cancel_risk.md")
print(f"Report written to reports/partB_cancel_risk.md ({time.time() - t0:.0f} s)")