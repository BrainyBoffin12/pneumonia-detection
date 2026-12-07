import argparse

import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers

from data_preprocessing import (
    IMAGE_SIZE,
    PROJECT_DIR,
    create_dataset,
    load_manifest,
)

MODELS_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"


def build_mobilenetv2_model():
    """Build a MobileNetV2 transfer-learning model (frozen base)."""

    inputs = keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))

    # Our data is in [0, 1]; MobileNetV2 expects [-1, 1].
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return keras.Model(inputs, outputs)


def compute_class_weights():
    """Give the rarer class (NORMAL) more importance during training."""

    df = load_manifest("train.csv")
    labels = (df["label"] == "PNEUMONIA").astype(int).values

    counts = np.bincount(labels)  # counts[0] = NORMAL, counts[1] = PNEUMONIA
    total = len(labels)

    weights = {
        0: total / (2 * counts[0]),
        1: total / (2 * counts[1]),
    }
    print("Class counts:", {"NORMAL": counts[0], "PNEUMONIA": counts[1]})
    print("Class weights:", weights)
    return weights


def train(epochs, learning_rate):
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # Only train and validation data are used here. The test set stays untouched.
    train_ds = create_dataset("train.csv", training=True)
    val_ds = create_dataset("validation.csv")

    model = build_mobilenetv2_model()
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )

    callbacks = [
        # Stop when validation AUC has not improved for 3 epochs,
        # and go back to the best weights seen.
        keras.callbacks.EarlyStopping(
            monitor="val_auc", mode="max", patience=3, restore_best_weights=True
        ),
        # Save the best model so far (protects against a crash or Colab disconnect).
        keras.callbacks.ModelCheckpoint(
            str(MODELS_DIR / "mobilenetv2_best.keras"),
            monitor="val_auc",
            mode="max",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        class_weight=compute_class_weights(),
        callbacks=callbacks,
    )

    pd.DataFrame(history.history).to_csv(
        RESULTS_DIR / "mobilenetv2_history.csv", index_label="epoch"
    )
    model.save(MODELS_DIR / "mobilenetv2_final.keras")
    print("Saved model and training history.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    train(args.epochs, args.learning_rate)