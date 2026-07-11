"""
1_explore_data.py

Loads the dataset, prints summary statistics, and saves a few plots to
outputs/ so you can visually understand what "normal" vs "theft/tamper"
consumption patterns look like.
"""

import matplotlib
matplotlib.use("Agg")  # no display needed, just save files
import matplotlib.pyplot as plt
import seaborn as sns
import os

from utils import load_dataset, FEATURE_COLS

os.makedirs("outputs", exist_ok=True)

print("=" * 60)
print("STEP 1: Data Exploration")
print("=" * 60)

df = load_dataset()

print(f"\nTotal rows: {len(df)}")
print(f"Columns: {list(df.columns)}")
print(f"\nClass balance:")
print(df["is_theft"].value_counts())
print(f"  ({df['is_theft'].mean()*100:.1f}% of rows are theft/tamper cases)")

print("\nSummary statistics:")
print(df[FEATURE_COLS].describe())

missing = df.isna().sum()
if missing.sum() > 0:
    print("\nMissing values found:")
    print(missing[missing > 0])
else:
    print("\nNo missing values.")

# --- Plot 1: Mean consumption distribution, normal vs theft ---
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="mean_consumption", hue="is_theft", bins=50, kde=True, alpha=0.6)
plt.title("Mean Daily Consumption: Normal (0) vs Theft/Tamper (1)")
plt.xlabel("Mean consumption (kWh/day)")
plt.savefig("outputs/mean_consumption_distribution.png", dpi=120, bbox_inches="tight")
plt.close()
print("\nSaved outputs/mean_consumption_distribution.png")

# --- Plot 2: Zero-reading streak distribution, normal vs theft ---
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="max_zero_streak_frac", hue="is_theft", bins=50, kde=True, alpha=0.6)
plt.title("Longest Zero/Missing-Reading Streak: Normal (0) vs Theft/Tamper (1)")
plt.xlabel("Fraction of observed period spent at zero/missing")
plt.savefig("outputs/zero_streak_distribution.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved outputs/zero_streak_distribution.png")

# --- Plot 3: Mean vs volatility of consumption, colored by theft label ---
plt.figure(figsize=(8, 6))
sample = df.sample(n=min(3000, len(df)), random_state=42)
sns.scatterplot(data=sample, x="mean_consumption", y="std_consumption", hue="is_theft", alpha=0.5, s=15)
plt.title("Consumption Level vs Volatility — Theft cases often show unusual combinations")
plt.xlabel("Mean consumption (kWh/day)")
plt.ylabel("Consumption std dev")
plt.savefig("outputs/mean_vs_std_consumption.png", dpi=120, bbox_inches="tight")
plt.close()
print("Saved outputs/mean_vs_std_consumption.png")

print("\nDone. Review the plots in outputs/, then run 2_prepare_features.py")
