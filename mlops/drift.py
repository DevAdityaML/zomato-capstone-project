"""Drift detection (Part E task 5): two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

PSI for a numeric input: 10 bins whose edges are the reference deciles; duplicate edges (features with few distinct
values) are dropped and the number of bins actually used is reported; the outer edges are opened to -inf/+inf so
every new value falls in a bin; an empty bin gets share 1e-4. PSI = sum over bins of (actual - expected) * ln(actual /
expected). A single bin gives PSI 0 by definition. Weather uses its categories clear, rain, heavy_rain and missing.
Status: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.
"""
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.features import NUMERIC_FEATURES

DRIFT_NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EMPTY_SHARE = 1e-4


def status(psi):
    if psi < 0.1:
        return "no drift"
    return "monitor" if psi <= 0.2 else "significant drift"


def _psi(expected, actual):
    expected = np.where(expected == 0, EMPTY_SHARE, expected)
    actual = np.where(actual == 0, EMPTY_SHARE, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(reference, current, n_bins=10):
    """Return (psi, bins_used) for one numeric column; missing values are ignored."""
    ref, cur = reference.dropna().to_numpy(float), current.dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, n_bins + 1)))
    bins = len(edges) - 1
    if bins <= 1:
        return 0.0, 1
    edges[0], edges[-1] = -np.inf, np.inf
    exp_share = np.histogram(ref, edges)[0] / len(ref)
    act_share = np.histogram(cur, edges)[0] / len(cur)
    return _psi(exp_share, act_share), bins


def psi_weather(reference, current):
    ref = reference.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATEGORIES, fill_value=0)
    cur = current.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATEGORIES, fill_value=0)
    return _psi(ref.to_numpy(), cur.to_numpy())


def drift_table(reference, current, comparison):
    rows = []
    for col in DRIFT_NUMERIC:
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        psi, bins = psi_numeric(reference[col], current[col])
        rows.append({"comparison": comparison, "feature": col,
                     "model feature": "yes" if col in NUMERIC_FEATURES else "not a model feature",
                     "bins used": bins, "KS statistic": float(ks.statistic), "KS p-value": float(ks.pvalue),
                     "PSI": psi, "status": status(psi)})
    psi = psi_weather(reference["weather"], current["weather"])
    rows.append({"comparison": comparison, "feature": "weather", "model feature": "yes",
                 "bins used": len(WEATHER_CATEGORIES), "KS statistic": np.nan, "KS p-value": np.nan,
                 "PSI": psi, "status": status(psi)})
    return pd.DataFrame(rows)


def shifted_copy(test, distance_add=4.0, heavy_rain_share=0.25, seed=42):
    """distance_km + 4; rows of every other weather value (missing included) relabelled heavy_rain at random until
    heavy_rain is exactly round(25% of rows). Returns (shifted, number of rows relabelled)."""
    shifted = test.copy()
    shifted["distance_km"] = shifted["distance_km"] + distance_add
    target = int(round(heavy_rain_share * len(shifted)))
    is_heavy = shifted["weather"] == "heavy_rain"
    need = target - int(is_heavy.sum())
    candidates = shifted.index[~is_heavy]
    chosen = np.random.default_rng(seed).choice(candidates, size=need, replace=False)
    shifted.loc[chosen, "weather"] = "heavy_rain"
    assert (shifted["weather"] == "heavy_rain").sum() == target
    return shifted, need