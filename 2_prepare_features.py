"""
2_prepare_features.py

Cleans the data and adds one derived feature on top of the per-entity
consumption-pattern statistics computed in utils.py (mean/std/min/max
consumption, zero-reading streaks, day-over-day volatility, trend):
  - Coefficient of variation (std relative to mean) — a scale-free measure
    of how erratic an entity's consumption is, which complements the raw
    std/mean features individually.

Saves the final feature set to data/processed.csv, ready for training.
"""

import pandas as pd
import numpy as np
import os

from utils import load_dataset, FEATURE_COLS

print("=" * 60)
print("STEP 2: Feature Engineering")
print("=" * 60)

df = load_dataset()

print(f"\nStarting with {len(df)} rows.")

# --- Clean ---
before = len(df)
df = df.dropna(subset=FEATURE_COLS)
after = len(df)
print(f"Dropped {before - after} rows with missing/invalid core readings.")

# --- Feature engineering ---
print("\nEngineering features...")

# Coefficient of variation: how volatile consumption is relative to its own
# average level — normal usage tends to vary within a stable band, while
# tampering/theft often produces disproportionately large swings.
df["coeff_of_variation"] = df["std_consumption"] / (df["mean_consumption"].abs() + 1e-3)

feature_cols = FEATURE_COLS + ["coeff_of_variation"]

# Replace any inf values created by division
df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
df = df.dropna(subset=feature_cols)

print(f"Final dataset: {len(df)} rows, {len(feature_cols)} features")
print(f"Class balance after cleaning:")
print(df["is_theft"].value_counts())

out_cols = feature_cols + ["is_theft"]
os.makedirs("data", exist_ok=True)
df[out_cols].to_csv("data/processed.csv", index=False)

print("\nSaved data/processed.csv")
print("Next: run 3_train_model.py")
