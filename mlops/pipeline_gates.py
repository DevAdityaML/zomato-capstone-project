"""Release gates (Part E task 3): data, model and output gates. Exit status 1 if any gate fails.

Run from the repository root:
    PYTHONPATH=. python mlops/pipeline_gates.py                                  # the real training data: passes
    PYTHONPATH=. python mlops/pipeline_gates.py --constant-column distance_km    # deliberately broken copy: fails
Options: --train PATH (default data/train.csv), --min-minority-share 0.05 (configurable, see below).

The gates check the SAVED models in models/ on the held-out test set. That is a release check of an already chosen
model, not model selection: nothing is tuned or picked from these numbers.
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from src.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_CANCEL, TARGET_ETA, build_features

EXPECTED_FEATURES = len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)     # 13 numeric + 5 categorical = 18
ETA_MIN_IMPROVEMENT = 0.30            # ETA test RMSE must be at least 30% below the mean baseline
PR_AUC_LIFT = 2.0                     # cancel-risk PR-AUC must be at least 2x the positive rate


def gate(name, checks):
    """checks: list of (passed, message). Prints each and returns True only if all passed."""
    ok = all(p for p, _ in checks)
    print(f"\n[{'PASS' if ok else 'FAIL'}] {name} gate")
    for passed, msg in checks:
        print(f"   {'ok  ' if passed else 'FAIL'} {msg}")
    return ok


def data_gate(train, eta_pipe, min_minority_share):
    feats = build_features(train, eta_pipe.named_steps["features"].kw_args["freq_counts"])
    imputed = eta_pipe.named_steps["prep"].transform(feats)          # the pipeline's own fitted imputers
    n_missing = int(np.isnan(np.asarray(imputed, dtype=float)).sum())
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    target_values = sorted(train[TARGET_CANCEL].dropna().unique().tolist())
    minority = float(train[TARGET_CANCEL].value_counts(normalize=True).min())
    return gate("Data quality", [
        (n_missing == 0, f"missing values after the pipeline's imputation: {n_missing}"),
        (feats.shape[1] == EXPECTED_FEATURES, f"feature count: {feats.shape[1]} (expected {EXPECTED_FEATURES})"),
        (target_values == [0, 1], f"cancelled target values: {target_values} (expected [0, 1])"),
        (not constant, f"constant features: {constant if constant else 'none'}"),
        (minority >= min_minority_share,
         f"minority-class share: {minority:.2%} (minimum {min_minority_share:.0%})"),
    ])


def model_and_output_gates(test, train, eta_pipe, cancel_pipe, threshold):
    eta_pred = eta_pipe.predict(test)
    rmse = root_mean_squared_error(test[TARGET_ETA], eta_pred)
    baseline = root_mean_squared_error(test[TARGET_ETA], np.full(len(test), train[TARGET_ETA].mean()))
    improvement = 1 - rmse / baseline
    prob = cancel_pipe.predict_proba(test)[:, 1]
    pos_rate = float(test[TARGET_CANCEL].mean())
    n_nan = int(np.isnan(prob).sum())
    pr_auc = float(average_precision_score(test[TARGET_CANCEL], prob)) if n_nan == 0 else float("nan")
    model_ok = gate("Model", [
        (improvement >= ETA_MIN_IMPROVEMENT,
         f"ETA test RMSE {rmse:.3f} vs mean baseline {baseline:.3f}: {improvement:.1%} lower "
         f"(minimum {ETA_MIN_IMPROVEMENT:.0%})"),
        (pr_auc >= PR_AUC_LIFT * pos_rate,
         f"cancel-risk PR-AUC {pr_auc:.3f} vs positive rate {pos_rate:.3f}: {pr_auc / pos_rate:.2f}x "
         f"(minimum {PR_AUC_LIFT:.0f}x)"),
        (n_nan == 0, f"NaN predicted probabilities: {n_nan}"),
    ])
    labels = (prob >= threshold).astype(int)
    output_ok = gate("Output", [
        (set(np.unique(labels)) <= {0, 1}, f"cancel-risk labels: {sorted(set(np.unique(labels).tolist()))} "
                                           f"(threshold {threshold})"),
        (bool((eta_pred > 0).all()), f"ETA predictions all positive: min {eta_pred.min():.2f} min"),
    ])
    return model_ok, output_ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--min-minority-share", type=float, default=0.05)
    ap.add_argument("--constant-column", help="make this column constant in a copy of the training data (demo of "
                                              "a failing run)")
    args = ap.parse_args()

    train = pd.read_csv(args.train)
    test = pd.read_csv(args.test)
    if args.constant_column:
        train = train.copy()
        train[args.constant_column] = train[args.constant_column].median()
        print(f"Deliberately broken copy of {args.train}: column '{args.constant_column}' set to a constant "
              f"({train[args.constant_column].iloc[0]})")
    eta_pipe = joblib.load("models/eta_pipeline.joblib")
    cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
    with open("models/cancel_threshold.json") as f:
        threshold = float(json.load(f)["threshold"])

    results = {"data": data_gate(train, eta_pipe, args.min_minority_share)}
    results["model"], results["output"] = model_and_output_gates(test, train, eta_pipe, cancel_pipe, threshold)
    failed = [k for k, ok in results.items() if not ok]
    print(f"\nRELEASE {'BLOCKED - failed gates: ' + ', '.join(failed) if failed else 'APPROVED - all gates passed'}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()