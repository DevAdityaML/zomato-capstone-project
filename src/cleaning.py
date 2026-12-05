"""Part A: cleaning, assertion checks, outlier flags and train-only imputation for orders.csv.

Every function here is imported by scripts/partA_clean_and_audit.py (and later Parts).
No statistic in this module is ever computed from the test set.
"""
import numpy as np
import pandas as pd

RAW_PATH = "data/orders.csv"
# The four columns whose missing cells are counted after every cleaning step.
MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
WEATHERS = ["clear", "rain", "heavy_rain"]
TS_MIN = pd.Timestamp("2026-01-01 00:00")
TS_MAX = pd.Timestamp("2026-04-30 23:59")
NUMERIC_IMPUTE_COLS = ["distance_km", "prep_time_min", "rider_load"]


def load_raw(path=RAW_PATH):
    """Load the raw file keeping the text 'NA' as text (cleaning step 2 converts it).

    keep_default_na=False stops pandas from turning 'NA' into NaN on load;
    na_values=[""] still loads genuinely empty cells as missing.
    """
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def count_missing(df):
    """Total missing cells across the four monitored columns."""
    return int(df[MISSING_COLS].isna().sum().sum())


def _log(log, step, df):
    log.append({"step": step, "rows": len(df), "missing_cells": count_missing(df)})


def clean_orders(df):
    """Apply the four cleaning steps in order and return (clean_df, log).

    log is a list of dicts {step, rows, missing_cells}, one per stage, starting with the raw data.
    order_value_inr and items are not altered beyond type conversion (extreme baskets stay for Part C),
    and remaining missing values are left in place.
    """
    log = []
    df = df.copy()
    _log(log, "raw", df)

    # Cleaning step 1: remove exact duplicate rows, keeping the first occurrence.
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    _log(log, "1. remove exact duplicates", df)

    # Cleaning step 2: standardise strings.
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].replace({"NA": np.nan})
    _log(log, "2. standardise strings (strip, title case, Bangalore, text NA)", df)

    # Cleaning step 3: correct types.
    # order_value_inr: 'INR 1,240' -> 1240.0 ; plain numeric strings parse directly.
    df["order_value_inr"] = (
        df["order_value_inr"].astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    # order_ts: parse each of the two formats with its own explicit format string.
    ts_text = df["order_ts"].astype(str)
    year_first = ts_text.str.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$")
    day_first = ts_text.str.match(r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$")
    assert (year_first | day_first).all(), "order_ts has a format that is neither of the two expected"
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed[year_first] = pd.to_datetime(ts_text[year_first], format="%Y-%m-%d %H:%M")
    parsed[day_first] = pd.to_datetime(ts_text[day_first], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    _log(log, "3. correct types (order_value_inr to float, order_ts to datetime)", df)

    # Cleaning step 4: remove impossible values (NaN distance is kept: it is missing, not impossible).
    impossible = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df.loc[~impossible].reset_index(drop=True)
    _log(log, "4. remove impossible values (items = 0, distance_km < 0)", df)

    return df, log


def run_assertions(df):
    """Plain assert checks that fail loudly if cleaning is incomplete."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CITIES), f"unexpected cities: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items below 1 remain"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance_km remains"
    assert df["order_ts"].notna().all(), "some order_ts failed to parse"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts is not datetime"
    assert df["order_ts"].between(TS_MIN, TS_MAX).all(), "order_ts outside 2026-01-01 .. 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    return True


def flag_outliers(train, test, col="order_value_inr"):
    """Add is_value_outlier using IQR fences learned on the training set only; rows are kept."""
    q1, q3 = train[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    train, test = train.copy(), test.copy()
    for d in (train, test):
        d["is_value_outlier"] = ((d[col] < low) | (d[col] > high)).astype(int)
    fences = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "low": float(low), "high": float(high)}
    counts = {"train": int(train["is_value_outlier"].sum()), "test": int(test["is_value_outlier"].sum())}
    return train, test, fences, counts


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) computed on train only, applied to both sets."""
    fill = {c: float(train[c].median()) for c in NUMERIC_IMPUTE_COLS}
    fill["weather"] = train["weather"].mode().iloc[0]
    train_i, test_i = train.copy(), test.copy()
    for d in (train_i, test_i):
        for c, v in fill.items():
            d[c] = d[c].fillna(v)
    assert train_i.isna().sum().sum() == 0, "training set still has missing values"
    assert test_i.isna().sum().sum() == 0, "test set still has missing values"
    return train_i, test_i, fill