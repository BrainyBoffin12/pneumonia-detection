
from pathlib import Path

import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from data_preprocessing import create_dataset


PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_DIR / "models" / "best_cnn_grouped.keras"

print("Loading model...")
model = tf.keras.models.load_model(MODEL_PATH, compile=False)

print("Loading validation dataset...")
dataset = create_dataset("validation_grouped.csv", training=False)

y_true = np.concatenate([labels.numpy() for _, labels in dataset])
y_prob = model.predict(dataset).ravel()

normal_probs = y_prob[y_true == 0]
pneumonia_probs = y_prob[y_true == 1]

plt.figure(figsize=(10, 6))

plt.hist(normal_probs, bins=30, alpha=0.7, label="NORMAL")
plt.hist(pneumonia_probs, bins=30, alpha=0.7, label="PNEUMONIA")

plt.xlabel("Predicted probability of pneumonia")
plt.ylabel("Number of images")
plt.title("CNN Prediction Distribution - Validation Dataset")
plt.legend()
plt.grid(axis="y", alpha=0.3)

plt.tight_layout()

output_path = PROJECT_DIR / "results" / "validation_prediction_distribution.png"
output_path.parent.mkdir(exist_ok=True)

plt.savefig(output_path, dpi=300)
plt.show()

print(f"\nChart saved to: {output_path}")
