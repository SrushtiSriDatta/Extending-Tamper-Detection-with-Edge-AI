# Smart Energy Meter — AI-Powered Theft & Tamper Detection (v2)

This project extends your original **Smart Energy Meter with Tamper Detection** (EMIC 2026 paper)
by replacing simple threshold-based tamper detection with a lightweight machine learning model
that can run on an edge device (microcontroller).

---

## Project Structure

```
smart-meter-ai/
├── data/                       <- put downloaded CSVs here
├── models/                     <- trained models get saved here
├── outputs/                    <- plots, evaluation results
├── 0_generate_synthetic_data.py  <- run this FIRST to test the pipeline works
├── 1_explore_data.py
├── 2_prepare_features.py
├── 3_train_model.py
├── 4_convert_to_edge.py
└── requirements.txt
```

---

## Step 0: Test the pipeline with synthetic data (do this first!)

Before downloading anything, run this to make sure everything works end-to-end:

```bash
pip install -r requirements.txt
python 0_generate_synthetic_data.py
python 1_explore_data.py
python 2_prepare_features.py
python 3_train_model.py
python 4_convert_to_edge.py
```

This generates fake but realistic data so you can see the whole pipeline run before
plugging in real datasets. If this works end-to-end, you know the code is solid.

---

## Step 1: Download the real datasets

**Dataset A — Kaggle "Theft Detection Scheme in Smart Grids"**
https://www.kaggle.com/datasets/ahmedrady66/theft-detection-scheme-in-smart-grids
- Download the CSV, save it as: `data/theft_detection_raw.csv`

**Dataset B — UCI "Individual Household Electric Power Consumption"**
https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
- Download and save as: `data/household_power_raw.csv`
  (the UCI file is `.txt` with `;` separators — rename it or note the format,
  the script handles both)

You'll need a free Kaggle account for Dataset A. UCI's dataset needs no account.

---

## Step 2: Run the real pipeline

Once both CSVs are in the `data/` folder:

```bash
python 1_explore_data.py        # prints stats, saves plots to outputs/
python 2_prepare_features.py    # cleans + engineers features -> data/processed.csv
python 3_train_model.py         # trains RandomForest + small Neural Net, saves both
python 4_convert_to_edge.py     # converts NN to TensorFlow Lite for edge deployment
```

Each script prints what it's doing and saves results — read the terminal output as you go.

---

## What each script actually does

| Script | What it does |
|---|---|
| `1_explore_data.py` | Loads both datasets, checks for missing values, prints summary stats, plots voltage/power distributions and saves them as PNGs in `outputs/` |
| `2_prepare_features.py` | Cleans missing data, engineers features that mirror what your hardware sensors measure (voltage drop rate, current spikes, sudden zero-readings), merges both datasets into one training set |
| `3_train_model.py` | Trains two models: a Random Forest (easy to interpret, good baseline) and a small Neural Network (better for edge deployment). Prints accuracy, precision, recall, and a confusion matrix. **Precision/recall matter more than raw accuracy here** — missing real theft (false negative) is worse than a false alarm |
| `4_convert_to_edge.py` | Converts the trained Neural Network into TensorFlow Lite format — a compressed model small enough to run on a microcontroller. Prints the size before/after conversion |

---

## For your Study Plan / application

Once this runs successfully, you'll be able to say:

> "I extended my published tamper-detection system by training a lightweight neural network
> to classify anomalous consumption patterns, achieving [X]% precision and [Y]% recall on
> held-out data, then compressed the model via TensorFlow Lite for deployment on
> resource-constrained microcontroller hardware — directly addressing the limitations of the
> threshold-based detection in my original EMIC 2026 paper."

Fill in the actual X/Y numbers once you run `3_train_model.py` on the real data.

---

## Notes

- If TensorFlow installation gives you trouble, `pip install tensorflow-cpu` is lighter and
  sufficient for this project (no GPU needed for a model this small).
- If you want to eventually flash this onto real hardware, look into **TensorFlow Lite Micro**
  or **Edge Impulse** (edgeimpulse.com) — Edge Impulse has a friendlier UI for going from
  trained model to actual microcontroller deployment, and could be a good next step after this.
