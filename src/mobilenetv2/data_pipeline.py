
from pathlib import Path

import pandas as pd
import tensorflow as tf


# Configuration
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 16
AUTOTUNE = tf.data.AUTOTUNE

tf.keras.utils.set_random_seed(42)


def reconnect_paths(df, dataset_root):
    """Reconnect manifest paths to the downloaded Kaggle dataset."""
    df = df.copy()

    df["filepath"] = df["filepath"].apply(
        lambda p: str(
            Path(dataset_root) / Path(p).relative_to(
                "data/raw/chest_xray"
            )
        )
    )

    return df


def load_manifests(dataset_root, processed_dir):
    """Load and reconnect grouped training, validation and test manifests."""
    processed_dir = Path(processed_dir)
    dataset_root = Path(dataset_root)

    train_df = pd.read_csv(processed_dir / "train_grouped.csv")
    val_df = pd.read_csv(processed_dir / "validation_grouped.csv")
    test_df = pd.read_csv(processed_dir / "test_original.csv")

    train_df = reconnect_paths(train_df, dataset_root)
    val_df = reconnect_paths(val_df, dataset_root)
    test_df = reconnect_paths(test_df, dataset_root)

    return train_df, val_df, test_df


def preprocess_image_pad(image_path, label):
    """Resize while preserving aspect ratio and adding padding."""
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize_with_pad(
        image, IMAGE_SIZE[0], IMAGE_SIZE[1]
    )

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def preprocess_image_direct(image_path, label):
    """Resize directly to the target dimensions."""
    image = tf.io.read_file(image_path)
    image = tf.io.decode_image(
        image, channels=3, expand_animations=False
    )
    image.set_shape([None, None, 3])

    image = tf.image.resize(image, IMAGE_SIZE)

    image = tf.cast(image, tf.float32) / 255.0

    return image, label


def create_dataset(df, preprocessing_function=preprocess_image_pad,
                   training=False):
    """Build a TensorFlow dataset from a manifest DataFrame."""
    labels = (df["label"] == "PNEUMONIA").astype("int32")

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
        preprocessing_function,
        num_parallel_calls=AUTOTUNE
    )

    return dataset.batch(BATCH_SIZE).prefetch(AUTOTUNE)
