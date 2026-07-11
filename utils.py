"""
utils.py — shared helper functions used by all pipeline scripts.
"""

import pandas as pd
import numpy as np
import os


FEATURE_COLS = [
    "mean_consumption",
    "std_consumption",
    "min_consumption",
    "max_consumption",
    "pct_zero_days",
    "max_zero_streak_frac",
    "mean_pct_change",
    "std_pct_change",
    "trend_ratio",
    "n_days",
]


def load_dataset():
    """
    Tries to load the real datasets first. Falls back to synthetic data
    if the real CSVs aren't in data/ yet. Prints clearly which one it used.

    Both real sources are summarized into one row per entity (a smart-meter
    user, or a rolling window of a household's history) describing the shape
    of its daily consumption time series — see FEATURE_COLS. This is
    necessary because the real Kaggle theft dataset only contains daily
    kWh consumption per user (no voltage/current readings), so features
    are built from consumption patterns rather than instantaneous
    electrical readings.

    Returns a combined, standardized DataFrame with columns:
    FEATURE_COLS + ["is_theft"]
    """
    theft_path = "data/theft_detection_raw.csv"
    household_path_csv = "data/household_power_raw.csv"
    household_path_txt = "data/household_power_raw.txt"
    synthetic_path = "data/synthetic_meter_data.csv"

    has_theft = os.path.exists(theft_path)
    has_household = os.path.exists(household_path_csv) or os.path.exists(household_path_txt)

    if has_theft or has_household:
        print("Real dataset file(s) detected in data/ — loading real data.")
        frames = []

        if has_theft:
            print(f"  Loading {theft_path} ...")
            theft_df = pd.read_csv(theft_path)
            theft_df = _standardize_theft_dataset(theft_df)
            frames.append(theft_df)
        else:
            print("  NOTE: theft_detection_raw.csv not found — skipping Dataset A.")

        if has_household:
            hh_path = household_path_csv if os.path.exists(household_path_csv) else household_path_txt
            print(f"  Loading {hh_path} ...")
            sep = ";" if hh_path.endswith(".txt") else ","
            household_df = pd.read_csv(hh_path, sep=sep, low_memory=False)
            household_df = _standardize_household_dataset(household_df)
            frames.append(household_df)
        else:
            print("  NOTE: household_power_raw file not found — skipping Dataset B.")

        combined = pd.concat(frames, ignore_index=True)
        return combined

    elif os.path.exists(synthetic_path):
        print("No real dataset files found — using SYNTHETIC data.")
        print("(Run 0_generate_synthetic_data.py first if you haven't, or")
        print(" download the real datasets per the README to use real data.)")
        return pd.read_csv(synthetic_path, parse_dates=["timestamp"])

    else:
        raise FileNotFoundError(
            "No data found at all. Run '0_generate_synthetic_data.py' first "
            "to test the pipeline, or download the real datasets per the README."
        )


def _max_streak(bool_mat):
    """
    For a 2D boolean array (n_entities, n_days), returns the length of the
    longest run of consecutive True values in each row.
    """
    n_rows, n_cols = bool_mat.shape
    counts = np.zeros(n_rows, dtype=np.int32)
    max_counts = np.zeros(n_rows, dtype=np.int32)
    for j in range(n_cols):
        counts = np.where(bool_mat[:, j], counts + 1, 0)
        max_counts = np.maximum(max_counts, counts)
    return max_counts


def _consumption_features(vals):
    """
    vals: 2D float array (n_entities, n_days) of daily consumption readings,
    NaN where a reading is missing.

    Returns one row of FEATURE_COLS per entity, describing the shape of its
    daily consumption time series (typical level, volatility, how often it
    goes silent/zero, and whether usage is trending down) — the kind of
    signal a real theft/tamper pattern shows up in when all you have is
    daily consumption totals.
    """
    observed = ~np.isnan(vals)
    n_days = observed.sum(axis=1)

    with np.errstate(all="ignore"):
        mean_c = np.nanmean(vals, axis=1)
        std_c = np.nanstd(vals, axis=1)
        min_c = np.nanmin(vals, axis=1)
        max_c = np.nanmax(vals, axis=1)

    zero_mask = observed & (vals == 0)
    zero_or_missing = zero_mask | ~observed
    pct_zero_days = zero_mask.sum(axis=1) / np.maximum(n_days, 1)
    max_zero_streak_frac = _max_streak(zero_or_missing) / vals.shape[1]

    diffs = np.diff(vals, axis=1)
    prev = vals[:, :-1]
    with np.errstate(all="ignore"):
        pct_change = diffs / (np.abs(prev) + 1e-3)
        mean_pct_change = np.nanmean(pct_change, axis=1)
        std_pct_change = np.nanstd(pct_change, axis=1)

    half = vals.shape[1] // 2
    with np.errstate(all="ignore"):
        first_half_mean = np.nanmean(vals[:, :half], axis=1)
        second_half_mean = np.nanmean(vals[:, half:], axis=1)
        trend_ratio = second_half_mean / (first_half_mean + 1e-3)

    return pd.DataFrame({
        "mean_consumption": mean_c,
        "std_consumption": std_c,
        "min_consumption": min_c,
        "max_consumption": max_c,
        "pct_zero_days": pct_zero_days,
        "max_zero_streak_frac": max_zero_streak_frac,
        "mean_pct_change": mean_pct_change,
        "std_pct_change": std_pct_change,
        "trend_ratio": trend_ratio,
        "n_days": n_days.astype(np.float32),
    })


def _standardize_theft_dataset(df):
    """
    Standardizes the Kaggle SGCC "Theft Detection Scheme in Smart Grids"
    dataset. On disk this is one row per consumer with columns:
    UserId, IsStealer, <date1>, <date2>, ... <dateN> — each date column
    holding that day's kWh consumption. There is no voltage/current in
    this dataset, so features are built from each user's consumption
    history (see _consumption_features).
    """
    id_cols = {"UserId", "IsStealer"}
    date_cols = [c for c in df.columns if c not in id_cols]

    is_theft = pd.to_numeric(df["IsStealer"], errors="coerce").fillna(0).astype(int)
    vals = df[date_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32)

    features = _consumption_features(vals)
    features["is_theft"] = is_theft.to_numpy()
    return features


def _standardize_household_dataset(df, window_days=60, stride_days=20):
    """
    Standardizes the UCI "Individual Household Electric Power Consumption"
    dataset. This dataset has no theft labels and only one household, so
    all rows are treated as is_theft=0 (normal usage). Its minute-level
    Global_active_power readings are aggregated into daily kWh, then split
    into overlapping rolling windows so it contributes multiple "normal
    behavior" examples in the same per-entity feature shape as Dataset A,
    rather than a single one.
    """
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    df["Global_active_power"] = pd.to_numeric(df["Global_active_power"], errors="coerce")
    df["date"] = pd.to_datetime(df["Date"], format="%d/%m/%Y", errors="coerce")
    df = df.dropna(subset=["date"])

    daily = df.groupby("date")["Global_active_power"].apply(lambda s: s.sum(skipna=True) / 60.0)
    daily = daily.sort_index()
    values = daily.to_numpy(dtype=np.float32)

    n = len(values)
    if n < window_days:
        window_days = max(n, 1)
        stride_days = window_days

    windows = []
    start = 0
    while start + window_days <= n:
        windows.append(values[start:start + window_days])
        start += stride_days

    if not windows:
        windows = [values]

    vals_matrix = np.vstack(windows)
    features = _consumption_features(vals_matrix)
    features["is_theft"] = 0
    return features
