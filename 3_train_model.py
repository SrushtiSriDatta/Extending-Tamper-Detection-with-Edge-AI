"""
3_train_model.py

Trains two models on the engineered features:
  1. Random Forest — a strong, easy-to-interpret baseline
  2. A small Neural Network — the one we'll actually convert for edge
     deployment in step 4 (Random Forests don't convert to TFLite well)

Prints accuracy, precision, recall, F1, and a confusion matrix for both.

NOTE on why precision/recall matter more than accuracy here:
Theft cases are a minority class (imbalanced data), so a model that just
predicts "no theft" for everything could still show high accuracy while
being useless. Recall (catching real theft cases) and precision (not
crying wolf too often) are the numbers that actually matter.
"""

import pandas as pd
import numpy as np
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

import tensorflow as tf
from tensorflow.keras import layers, models

print("=" * 60)
print("STEP 3: Model Training")
print("=" * 60)

os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)

df = pd.read_csv("data/processed.csv")
feature_cols = [c for c in df.columns if c != "is_theft"]

X = df[feature_cols].values
y = df["is_theft"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain set: {len(X_train)} rows | Test set: {len(X_test)} rows")

# Scale features — important for the neural network, harmless for the forest
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

results = {}

# ---------------------------------------------------------------
# Model 1: Random Forest (baseline)
# ---------------------------------------------------------------
print("\n--- Training Random Forest (baseline) ---")
rf = RandomForestClassifier(
    n_estimators=150, max_depth=10, class_weight="balanced", random_state=42
)
rf.fit(X_train, y_train)
rf_preds = rf.predict(X_test)

results["random_forest"] = {
    "accuracy": accuracy_score(y_test, rf_preds),
    "precision": precision_score(y_test, rf_preds, zero_division=0),
    "recall": recall_score(y_test, rf_preds, zero_division=0),
    "f1": f1_score(y_test, rf_preds, zero_division=0),
}

print(f"Accuracy:  {results['random_forest']['accuracy']:.3f}")
print(f"Precision: {results['random_forest']['precision']:.3f}")
print(f"Recall:    {results['random_forest']['recall']:.3f}")
print(f"F1 score:  {results['random_forest']['f1']:.3f}")
print("\nConfusion matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, rf_preds))

# Feature importance — useful for your write-up: which signals matter most
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nTop 5 most important features for detecting theft/tampering:")
print(importances.head(5))
importances.to_csv("outputs/feature_importance.csv")

# ---------------------------------------------------------------
# Model 2: Small Neural Network (for edge deployment)
# ---------------------------------------------------------------
print("\n--- Training Neural Network (for edge deployment) ---")

n_features = X_train_scaled.shape[1]

nn_model = models.Sequential([
    layers.Input(shape=(n_features,)),
    layers.Dense(16, activation="relu"),
    layers.Dense(8, activation="relu"),
    layers.Dense(1, activation="sigmoid"),
])

nn_model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"],
)

# Class weighting since theft cases are rarer
n_pos = y_train.sum()
n_neg = len(y_train) - n_pos
class_weight = {0: 1.0, 1: n_neg / max(n_pos, 1)}

history = nn_model.fit(
    X_train_scaled, y_train,
    validation_split=0.15,
    epochs=30,
    batch_size=32,
    class_weight=class_weight,
    verbose=0,
)

nn_probs = nn_model.predict(X_test_scaled, verbose=0).flatten()
nn_preds = (nn_probs >= 0.5).astype(int)

results["neural_network"] = {
    "accuracy": accuracy_score(y_test, nn_preds),
    "precision": precision_score(y_test, nn_preds, zero_division=0),
    "recall": recall_score(y_test, nn_preds, zero_division=0),
    "f1": f1_score(y_test, nn_preds, zero_division=0),
}

print(f"Accuracy:  {results['neural_network']['accuracy']:.3f}")
print(f"Precision: {results['neural_network']['precision']:.3f}")
print(f"Recall:    {results['neural_network']['recall']:.3f}")
print(f"F1 score:  {results['neural_network']['f1']:.3f}")
print("\nConfusion matrix (rows=actual, cols=predicted):")
print(confusion_matrix(y_test, nn_preds))

n_params = nn_model.count_params()
print(f"\nNeural network size: {n_params} parameters (small enough for edge deployment)")

# ---------------------------------------------------------------
# Save everything
# ---------------------------------------------------------------
import pickle
with open("models/random_forest.pkl", "wb") as f:
    pickle.dump(rf, f)
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("models/feature_columns.json", "w") as f:
    json.dump(feature_cols, f)

nn_model.save("models/neural_network.keras")

with open("outputs/model_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("\nSaved models to models/ and results to outputs/model_results.json")
print("Next: run 4_convert_to_edge.py to prepare the neural net for microcontroller deployment")
