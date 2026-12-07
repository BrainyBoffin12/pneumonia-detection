
from pathlib import Path

import tensorflow as tf

from src.cnn_model import build_cnn_model
from src.data_preprocessing import create_dataset


# Reproducibility
tf.keras.utils.set_random_seed(42)


# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)
RESULTS_DIR.mkdir(exist_ok=True)


def train_model():

    # Load training and validation data
    train_dataset = create_dataset("train_grouped.csv", training=True)
    val_dataset = create_dataset("validation_grouped.csv", training=False)

    # Build the CNN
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

    # Save the best model and stop when necessary
    callbacks = [

        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(MODEL_DIR / "best_cnn_grouped.keras"),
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
            str(RESULTS_DIR / "cnn_grouped_training_history.csv")
        )
    ]

    # Train the model
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=20,
        callbacks=callbacks
    )

    print("Training completed!")

    return model, history


if __name__ == "__main__":
    train_model()
