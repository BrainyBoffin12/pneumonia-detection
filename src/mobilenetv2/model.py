
import tensorflow as tf
from tensorflow.keras import layers, models


def build_model():
    """Build MobileNetV2 with an ImageNet-pretrained backbone."""

    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet"
    )

    # Initially freeze the pretrained backbone
    base_model.trainable = False

    inputs = layers.Input(shape=(224, 224, 3))

    # Convert [0, 1] pixels to MobileNetV2 preprocessing range
    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        inputs * 255.0
    )

    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)

    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = models.Model(inputs, outputs)

    return model, base_model


def compile_model(model, learning_rate=0.0001):
    """Compile the model for binary classification."""

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=learning_rate
        ),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc")
        ]
    )


def unfreeze_for_fine_tuning(base_model):
    """Unfreeze only the last 30 layers, keeping BatchNorm frozen."""

    base_model.trainable = True

    for layer in base_model.layers[:-30]:
        layer.trainable = False

    for layer in base_model.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
