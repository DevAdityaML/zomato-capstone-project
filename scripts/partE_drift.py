"""Part E task 5: drift tables (reference = data/train.csv) for the test set and a deliberately shifted test set.

Run from the repository root:
    PYTHONPATH=. python scripts/partE_drift.py
Writes reports/drift_results.csv and the 'drift' section of reports/partE_serving_and_responsible_ai.md.
"""
import pandas as pd

from mlops.drift import drift_table, shifted_copy
from mlops.parte import ORDER, REPORT, TITLE
from src.reporting import Report, write_section

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
shifted, relabelled = shifted_copy(test)
heavy_ref = int((test["weather"] == "heavy_rain").sum())
heavy_new = int((shifted["weather"] == "heavy_rain").sum())
print(f"Reference train rows {len(train)} (missing weather {train['weather'].isna().sum()}); test rows {len(test)} "
      f"(missing weather {test['weather'].isna().sum()}); heavy_rain in test {heavy_ref} -> {heavy_new} in the shifted "
      f"copy ({relabelled} rows relabelled)")

tab_test = drift_table(train, test, "train vs test")
tab_shift = drift_table(train, shifted, "train vs shifted test")
results = pd.concat([tab_test, tab_shift], ignore_index=True)
results.to_csv("reports/drift_results.csv", index=False)
show = ["feature", "model feature", "bins used", "KS statistic", "KS p-value", "PSI", "status"]
print("\n(a) train vs test\n" + tab_test[show].to_string(index=False))
print("\n(b) train vs shifted test\n" + tab_shift[show].to_string(index=False))

# the brief's acceptance conditions
assert (tab_test["PSI"] <= 0.2).all(), "the unshifted test set should show no PSI above 0.2"
assert float(tab_shift.loc[tab_shift["feature"] == "distance_km", "PSI"].iloc[0]) > 0.2
assert int(tab_test.loc[tab_test["feature"] == "promo_used", "bins used"].iloc[0]) == 1

rep = Report("drift")
rep.h("Drift detection (task 5)")
rep.p("`mlops/drift.py` compares each input with `data/train.csv` (the reference) using the two-sample "
      "Kolmogorov-Smirnov test and the Population Stability Index: 10 bins whose edges are the reference deciles, "
      "duplicate edges dropped (the bins actually used are reported), outer edges opened to minus and plus infinity, "
      "empty bins given share 1e-4, missing values ignored. Weather uses four categories (clear, rain, heavy_rain, "
      "missing). Status: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift. `prep_time_min` "
      "is monitored as a data input although the leakage register kept it out of the model.")
rep.p(f"**(a) Reference (train, {len(train):,} rows) vs test ({len(test):,} rows):**")
rep.table(tab_test[show])
rep.p(f"**(b) Reference vs a shifted copy of the test set:** `distance_km` increased by 4, and {relabelled} rows of "
      f"other weather values (missing included) relabelled heavy_rain at random (seed 42), taking heavy_rain from "
      f"{heavy_ref} to {heavy_new} of {len(shifted):,} rows (25 percent):")
rep.table(tab_shift[show])
flagged = tab_shift.loc[tab_shift["status"] != "no drift", "feature"].tolist()
rep.p(f"The unshifted test set shows no feature with PSI above 0.2, as expected from a random split. The shifted set "
      f"is flagged on {', '.join(flagged)}. Features with few distinct values use fewer bins (`promo_used` collapses "
      f"to one bin, so its PSI is 0 by definition - a share change there is still caught by the KS test). Both "
      f"tables are also saved as `reports/drift_results.csv`.")
rep.p("**Retraining rule:** any model feature with PSI above 0.2 for two consecutive weekly checks, or a monitored "
      "business metric (ETA RMSE on delivered orders, cancel-risk precision at the threshold) degrading more than 10 "
      "percent from its release value, triggers a retraining on the latest 90 days of data, which must pass "
      "`mlops/pipeline_gates.py` before release. A single week between 0.1 and 0.2 only raises a monitoring ticket, "
      "so that seasonal blips do not cause needless retraining.")
write_section(REPORT, "drift", rep.body(), TITLE, ORDER)
print(f"\nDrift tables saved to reports/drift_results.csv and written to {REPORT}")