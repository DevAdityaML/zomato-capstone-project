"""Feature engineering shared by training (Part B) and serving (Part E).

build_features(df, freq_counts) is the FIRST step of every saved pipeline, wrapped as
FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}), so the training-set
restaurant frequency counts travel inside the pickled pipeline and are never recomputed from new data.
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
RESTAURANTS_PATH = "data/restaurants.csv"
TARGET_ETA = "delivery_time_min"
TARGET_CANCEL = "cancelled"

# Raw order columns the ETA model reads (everything else in orders.csv is excluded - see the leakage register).
RAW_INPUT_COLS = ["restaurant_id", "order_ts", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]

# Columns produced by build_features, split by how the column transformer treats them.
NUMERIC_FEATURES = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
                    "rating", "avg_prep_min", "price_tier", "hour_sin", "hour_cos", "is_peak",
                    "restaurant_freq", "distance_x_rain"]
CATEGORICAL_FEATURES = ["city", "weather", "payment_mode", "cuisine", "distance_band"]

_RESTAURANTS = None


def _restaurants():
    """Load restaurants.csv once (it is static reference data, not learned from orders)."""
    global _RESTAURANTS
    if _RESTAURANTS is None:
        _RESTAURANTS = pd.read_csv(RESTAURANTS_PATH)
    return _RESTAURANTS


def restaurant_freq_counts(train):
    """{restaurant_id: number of training orders}; computed ONCE on the training set (uses no target)."""
    return train["restaurant_id"].value_counts().to_dict()


def build_features(df, freq_counts):
    """Turn raw order rows into model features. Pure function of the row plus the frozen freq_counts.

    (a) joins restaurants.csv, (b) hour and peak flag (19-21 inclusive), (c) cyclical hour sin/cos,
    (d) restaurant_id frequency encoding via freq_counts (unknown id -> 0),
    (e) interaction distance_km x rain indicator, and a binned feature (distance band: 0-2, 2-5, 5+ km).
    Missing values are left as NaN; the imputers in the column transformer fill them.
    """
    out = df[RAW_INPUT_COLS].copy()
    out.index = df.index
    rest = _restaurants().set_index("restaurant_id")
    for col in ["cuisine", "rating", "avg_prep_min", "price_tier"]:
        out[col] = out["restaurant_id"].map(rest[col])

    hour = pd.to_datetime(out["order_ts"]).dt.hour
    out["is_peak"] = ((hour >= 19) & (hour <= 21)).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0).astype(float)
    rain = out["weather"].isin(["rain", "heavy_rain"]).astype(float)
    rain[out["weather"].isna()] = np.nan          # unknown weather -> unknown interaction (imputed later)
    out["distance_x_rain"] = out["distance_km"] * rain
    # Binned feature: distance band. A missing distance stays missing (the categorical imputer fills it).
    band = pd.cut(out["distance_km"], bins=[0, 2, 5, np.inf], labels=["short_0_2km", "medium_2_5km", "long_5km_plus"])
    out["distance_band"] = band.astype(object).where(band.notna(), np.nan)

    return out[NUMERIC_FEATURES + CATEGORICAL_FEATURES]


def make_preprocessor(linear):
    """Column transformer: median-impute + scale numerics; mode-impute + one-hot categoricals.

    linear=True uses OneHotEncoder(drop="first") so the design matrix with an intercept has full rank.
    """
    ohe = (OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False) if linear
           else OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    num = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    cat = Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", ohe)])
    return ColumnTransformer([("num", num, NUMERIC_FEATURES), ("cat", cat, CATEGORICAL_FEATURES)])


def make_pipeline(model, freq_counts, linear):
    """build_features -> preprocessing -> model. The single code path for training and serving."""
    return Pipeline([
        ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})),
        ("prep", make_preprocessor(linear)),
        ("model", model),
    ])


def eta_validation_split(train):
    """The one ETA validation split, reused everywhere: 80/20 random split of the training set, seed 42."""
    return train_test_split(train, test_size=0.2, random_state=SEED)


def file_sha256(path, text=False):
    """SHA-256 hash of a file (used for data_version and model artefact hashes).

    text=True (for CSV data) hashes the content with LF line endings: Windows writes CSV files with CRLF and git
    stores them with LF, so without this the same data would get a different hash on Windows and on a clone."""
    with open(path, "rb") as f:
        content = f.read()
    if text:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()