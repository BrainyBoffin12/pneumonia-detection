
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf


# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"


# Data augmentation (training images only)
data_augmentation = tf.keras.Sequential([
    tf.keras.layers.RandomRotation(0.03),
    tf.keras.layers.RandomZoom(0.05),
    tf.keras.layers.RandomTranslation(
        height_factor=0.03,
        width_factor=0.03
    ),
], name="data_augmentation")


def load_manifest(csv_name):

    csv_path = PROCESSED_DIR / csv_name

    df = pd.read_csv(csv_path)

    df["filepath"] = df["filepath"].apply(
        lambda path: str(PROJECT_DIR / path)
    )

    return df


def preprocess_image(image_path, label):

    image = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image,
        channels=3,
        expand_animations=False
    )

    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image,
        IMAGE_SIZE[0],
        IMAGE_SIZE[1]
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def create_dataset(csv_name, training=False):

    df = load_manifest(csv_name)

    labels = (
        df["label"] == "PNEUMONIA"
    ).astype(np.int32)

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

    # Apply augmentation only to training images
    if training:
        dataset = dataset.map(
            lambda image, label: (
                data_augmentation(image, training=True),
                label
            ),
            num_parallel_calls=tf.data.AUTOTUNE
        )

    dataset = dataset.batch(BATCH_SIZE)

    dataset = dataset.prefetch(tf.data.AUTOTUNE)

    return dataset
