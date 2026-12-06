
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


def load_manifest(csv_name):
    """Load a dataset manifest and resolve image paths."""

    csv_path = PROCESSED_DIR / csv_name
    df = pd.read_csv(csv_path)

    df["filepath"] = df["filepath"].apply(
        lambda path: str(PROJECT_DIR / path)
    )

    return df


def preprocess_image(image_path, label):
    """Load, resize, normalize and prepare one X-ray image."""

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    # Resize while preserving aspect ratio
    image = tf.image.resize_with_pad(
        image,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1]
    )

    # Normalize pixels to [0, 1]
    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def create_dataset(csv_name, training=False):
    """Build a TensorFlow dataset from a CSV manifest."""

    df = load_manifest(csv_name)

    # Encode labels: NORMAL = 0, PNEUMONIA = 1
    labels = (df["label"] == "PNEUMONIA").astype(np.int32)

    dataset = tf.data.Dataset.from_tensor_slices(
        (df["filepath"].values, labels.values)
    )

    if training:
        dataset = dataset.shuffle(
            buffer_size=len(df),
            seed=42,
            reshuffle_each_iteration=True
        )

    dataset = dataset.map(
        preprocess_image,
        num_parallel_calls=tf.data.AUTOTUNE
    )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
