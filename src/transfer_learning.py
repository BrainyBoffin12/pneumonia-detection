from tensorflow import keras
from tensorflow.keras import layers

from data_preprocessing import IMAGE_SIZE


def build_mobilenetv2_model():
    """Build a MobileNetV2 transfer-learning model (frozen base)."""

    inputs = keras.Input(shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3))

    # Our data is in [0, 1]; MobileNetV2 expects [-1, 1].
    # x * 2 - 1 converts one range into the other.
    x = layers.Rescaling(scale=2.0, offset=-1.0)(inputs)

    base_model = keras.applications.MobileNetV2(
        input_shape=(IMAGE_SIZE[0], IMAGE_SIZE[1], 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False  # freeze the pretrained knowledge

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.2)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    return keras.Model(inputs, outputs)


if __name__ == "__main__":
    model = build_mobilenetv2_model()
    model.summary()