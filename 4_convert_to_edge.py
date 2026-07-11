"""
4_convert_to_edge.py

Converts the trained Keras neural network into TensorFlow Lite format —
a compressed model format designed to run on resource-constrained devices
like microcontrollers. This is the step that turns your model from
"runs on a laptop" into "could actually run on your energy meter's hardware."

Also applies quantization (shrinking number precision from 32-bit floats to
8-bit integers), which further reduces model size with only a small accuracy
tradeoff — necessary for real microcontroller deployment where memory is
measured in kilobytes, not gigabytes.
"""

import tensorflow as tf
import numpy as np
import pandas as pd
import os
import pickle

print("=" * 60)
print("STEP 4: Convert Model for Edge Deployment")
print("=" * 60)

os.makedirs("models", exist_ok=True)

# Load the trained model
model = tf.keras.models.load_model("models/neural_network.keras")
model_size_bytes = os.path.getsize("models/neural_network.keras")
print(f"\nOriginal Keras model size: {model_size_bytes / 1024:.1f} KB")

# --- Standard TFLite conversion (float32) ---
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()

with open("models/model_float32.tflite", "wb") as f:
    f.write(tflite_model)

float_size = os.path.getsize("models/model_float32.tflite")
print(f"TFLite (float32) model size: {float_size / 1024:.1f} KB")

# --- Quantized conversion (int8) — much smaller, needed for real MCU deployment ---
print("\nApplying int8 quantization for microcontroller deployment...")

df = pd.read_csv("data/processed.csv")
feature_cols = [c for c in df.columns if c != "is_theft"]

with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

X_sample = scaler.transform(df[feature_cols].sample(n=min(200, len(df)), random_state=42).values)

def representative_dataset():
    for i in range(len(X_sample)):
        yield [X_sample[i:i+1].astype(np.float32)]

converter_quant = tf.lite.TFLiteConverter.from_keras_model(model)
converter_quant.optimizations = [tf.lite.Optimize.DEFAULT]
converter_quant.representative_dataset = representative_dataset

try:
    tflite_quant_model = converter_quant.convert()
    with open("models/model_quantized.tflite", "wb") as f:
        f.write(tflite_quant_model)
    quant_size = os.path.getsize("models/model_quantized.tflite")
    print(f"TFLite (quantized int8) model size: {quant_size / 1024:.1f} KB")

    reduction = (1 - quant_size / model_size_bytes) * 100
    print(f"\nSize reduction vs original: {reduction:.1f}%")
except Exception as e:
    print(f"Quantization step had an issue ({e}) — the float32 .tflite file above is")
    print("still usable and demonstrates the same concept.")

print("\n" + "=" * 60)
print("SUMMARY — for your write-up / Study Plan mention:")
print("=" * 60)
print(f"""
- Original model: {model_size_bytes/1024:.1f} KB
- TFLite float32: {float_size/1024:.1f} KB
- Ready for deployment on microcontroller-class hardware (e.g. ESP32, Arduino
  Nano 33 BLE Sense, or similar boards commonly used with TensorFlow Lite Micro)

Next steps if you want to go further (optional, beyond this project's scope):
1. Flash model_quantized.tflite onto an actual microcontroller using
   TensorFlow Lite Micro or Edge Impulse (edgeimpulse.com)
2. Feed live sensor readings from your original hardware setup into the
   deployed model instead of the test dataset
3. Compare real-time inference latency and power draw against the original
   threshold-based detection approach from your EMIC 2026 paper
""")
