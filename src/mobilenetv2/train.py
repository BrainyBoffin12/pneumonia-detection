
from pathlib import Path

import tensorflow as tf

from src.mobilenetv2.data_pipeline import (
    load_manifests,
    create_dataset,
    preprocess_image_pad
)
from src.mobilenetv2.model import (
    build_model,
    compile_model,
    unfreeze_for_fine_tuning
)


# Project directories
PROJECT_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

tf.keras.utils.set_random_seed(42)


def train_frozen(model, train_dataset, val_dataset):
    """Train MobileNetV2 with its pretrained backbone frozen."""

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "best_mobilenetv2.keras",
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
            RESULTS_DIR / "mobilenetv2_training_history.csv"
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=20,
        callbacks=callbacks
    )

    return history


def fine_tune(model, base_model, train_dataset, val_dataset):
    """Fine-tune the last 30 backbone layers."""

    unfreeze_for_fine_tuning(base_model)

    compile_model(model, learning_rate=0.00001)

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            MODEL_DIR / "best_mobilenetv2_finetuned.keras",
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
            RESULTS_DIR / "mobilenetv2_finetuning_history.csv"
        )
    ]

    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=15,
        callbacks=callbacks
    )

    return history


def main(dataset_root):
    """Run frozen training followed by fine-tuning."""

    processed_dir = PROJECT_DIR / "data" / "processed"

    train_df, val_df, _ = load_manifests(
        dataset_root,
        processed_dir
    )

    train_dataset = create_dataset(
        train_df,
        preprocess_image_pad,
        training=True
    )

    val_dataset = create_dataset(
        val_df,
        preprocess_image_pad
    )

    model, base_model = build_model()
    compile_model(model)

    print("\nStarting frozen feature extraction...")
    train_frozen(model, train_dataset, val_dataset)

    print("\nStarting fine-tuning...")
    fine_tune(model, base_model, train_dataset, val_dataset)

    print("\nTraining completed!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        required=True,
        help="Path to the downloaded chest_xray directory"
    )

    args = parser.parse_args()
    main(args.dataset_root)
