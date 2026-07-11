"""
0_generate_synthetic_data.py

Generates realistic-looking synthetic smart meter data so you can test the
entire pipeline BEFORE downloading the real Kaggle/UCI datasets.

Run this first. If everything downstream works with this fake data,
you know the pipeline is solid and ready for real data.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

os.makedirs("data", exist_ok=True)

N_NORMAL = 4000
N_THEFT = 800  # theft/tamper cases are naturally rarer -> imbalanced, like real life

print("Generating synthetic 'normal' usage readings...")

# Normal households: voltage stays close to 230V (standard), current follows
# a realistic daily pattern, power factor stays reasonable
timestamps = pd.date_range("2025-01-01", periods=N_NORMAL, freq="15min")
hour_of_day = timestamps.hour + timestamps.minute / 60

# Daily load curve: low at night, peaks morning + evening
daily_pattern = (
    1.5
    + 1.2 * np.sin((hour_of_day - 7) / 24 * 2 * np.pi)
    + 0.8 * np.sin((hour_of_day - 19) / 12 * 2 * np.pi)
)
daily_pattern = np.clip(daily_pattern, 0.3, None)

normal_voltage = np.random.normal(230, 3, N_NORMAL)
normal_current = daily_pattern + np.random.normal(0, 0.15, N_NORMAL)
normal_current = np.clip(normal_current, 0.05, None)
normal_power = normal_voltage * normal_current
normal_global_reactive = normal_power * np.random.uniform(0.05, 0.15, N_NORMAL)
normal_sub_metering_1 = np.random.uniform(0, 2, N_NORMAL)  # kitchen
normal_sub_metering_2 = np.random.uniform(0, 1.5, N_NORMAL)  # laundry
normal_sub_metering_3 = np.random.uniform(0, 3, N_NORMAL)  # water heater/AC

normal_df = pd.DataFrame({
    "timestamp": timestamps,
    "voltage": normal_voltage,
    "current": normal_current,
    "global_active_power": normal_power,
    "global_reactive_power": normal_global_reactive,
    "sub_metering_1": normal_sub_metering_1,
    "sub_metering_2": normal_sub_metering_2,
    "sub_metering_3": normal_sub_metering_3,
    "is_theft": 0,
})

print("Generating synthetic 'theft/tamper' readings...")

# Theft/tamper patterns based on what your original paper's sensors were designed to catch:
# - Sudden voltage drops (bypassed meter)
# - Current readings inconsistent with voltage (tampered current sensor)
# - Sudden zero-readings while other signs of usage continue (magnetic interference on meter)
theft_timestamps = pd.date_range("2025-01-01", periods=N_THEFT, freq="37min")
theft_type = np.random.choice(["voltage_drop", "current_mismatch", "zero_reading"], N_THEFT)

theft_voltage = np.where(
    theft_type == "voltage_drop",
    np.random.normal(180, 15, N_THEFT),   # abnormal drop
    np.random.normal(230, 3, N_THEFT),
)
theft_current = np.where(
    theft_type == "current_mismatch",
    np.random.uniform(3, 6, N_THEFT),      # current way too high for reported power
    np.where(
        theft_type == "zero_reading",
        np.random.uniform(0, 0.05, N_THEFT),  # near-zero despite other activity
        np.random.uniform(0.5, 2, N_THEFT),
    ),
)
theft_power = theft_voltage * theft_current
theft_global_reactive = theft_power * np.random.uniform(0.2, 0.5, N_THEFT)  # unusual reactive ratio
theft_sub_metering_1 = np.random.uniform(0.5, 3, N_THEFT)
theft_sub_metering_2 = np.random.uniform(0.5, 2.5, N_THEFT)
theft_sub_metering_3 = np.random.uniform(0.5, 4, N_THEFT)  # sub-meters show activity despite main meter anomaly

theft_df = pd.DataFrame({
    "timestamp": theft_timestamps,
    "voltage": theft_voltage,
    "current": theft_current,
    "global_active_power": theft_power,
    "global_reactive_power": theft_global_reactive,
    "sub_metering_1": theft_sub_metering_1,
    "sub_metering_2": theft_sub_metering_2,
    "sub_metering_3": theft_sub_metering_3,
    "is_theft": 1,
})

combined = pd.concat([normal_df, theft_df], ignore_index=True)
combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle

out_path = "data/synthetic_meter_data.csv"
combined.to_csv(out_path, index=False)

print(f"\nDone. Wrote {len(combined)} rows to {out_path}")
print(f"  Normal readings: {len(normal_df)}")
print(f"  Theft/tamper readings: {len(theft_df)}")
print("\nNext: run 1_explore_data.py (it will use this synthetic file automatically")
print("if the real Kaggle/UCI CSVs aren't found in data/)")
