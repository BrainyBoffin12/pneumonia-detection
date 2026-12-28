
from pathlib import Path

import tensorflow as tf

from cnn_model import build_cnn_model
from data_preprocessing import create_dataset


# Reproducibility
tf.keras.utils.set_random_seed(42)


# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def train_model():

    print("Loading CNN training dataset...")

    # Load training and validation data
    train_dataset = create_dataset(
        "train_grouped.csv",
        training=True
    )

    val_dataset = create_dataset(
        "validation_grouped.csv",
        training=False
    )

    print("Building CNN model...")

    model = build_cnn_model()

    # Configure the learning process
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )

    # Save this experiment separately
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_cnn_augmented.keras"),
            monitor="val_loss",
            save_best_only=True,
            mode="min"
        ),

        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        ),

        tf.keras.callbacks.CSVLogger(
            str(RESULTS_DIR / "cnn_augmented_training_history.csv")
        )
    ]

    print("Starting CNN training...")

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=20,
        callbacks=callbacks
    )

    print("\nCNN training completed!")

    return model, history


if __name__ == "__main__":
    train_model()
