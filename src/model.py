"""CNN architecture (Report Section 5.2, Steps 8-9).

Input  : 48 x 96 RGB parking-slot image (already preprocessed, values 0..1)
Augment: random brightness / contrast / shifts / flips  -> robustness to
         lighting, weather and small camera movement (training only)
Block 1: Conv 3x3 (32)  -> BatchNorm -> ReLU -> Conv 3x3 (32) -> ReLU -> MaxPool
Block 2: Conv 3x3 (64)  -> BatchNorm -> ReLU -> Conv 3x3 (64) -> ReLU -> MaxPool
Block 3: Conv 3x3 (128) -> BatchNorm -> ReLU -> MaxPool
Head   : GlobalAveragePooling -> Dense(64, ReLU) -> Dropout(0.4) -> Dense(2, Softmax)
Output : P(empty), P(occupied)
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import tensorflow as tf  # noqa: E402
from tensorflow import keras  # noqa: E402
from tensorflow.keras import layers  # noqa: E402

from .preprocessing import IMG_H, IMG_W  # noqa: E402


def augmentation():
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomTranslation(0.08, 0.08, fill_mode="nearest"),
            layers.RandomZoom(0.08, fill_mode="nearest"),
            layers.RandomBrightness(0.35, value_range=(0.0, 1.0)),
            layers.RandomContrast(0.35),
        ],
        name="augmentation",
    )


def conv_block(x, filters, kernel_size=3, double=True, bn_momentum=0.99):
    x = layers.Conv2D(filters, kernel_size, padding="same", use_bias=False)(x)
    x = layers.BatchNormalization(momentum=bn_momentum)(x)
    x = layers.ReLU()(x)
    if double:
        x = layers.Conv2D(filters, kernel_size, padding="same", activation="relu")(x)
    return layers.MaxPooling2D(2)(x)


def build_model(learning_rate=1e-3, base_filters=32, kernel_size=3, dense_units=64, dropout=0.4,
                bn_momentum=0.99):
    """Hyper-parameters (Report Step 12) can be changed here or from tools/tune.py.
    The final model uses the defaults: 32 base filters, 3x3 kernels, Dense 64, dropout 0.4."""
    inputs = keras.Input(shape=(IMG_H, IMG_W, 3), name="slot_image")
    x = augmentation()(inputs)
    x = conv_block(x, base_filters, kernel_size, bn_momentum=bn_momentum)
    x = conv_block(x, base_filters * 2, kernel_size, bn_momentum=bn_momentum)
    x = conv_block(x, base_filters * 4, kernel_size, double=False, bn_momentum=bn_momentum)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(2, activation="softmax", name="softmax")(x)
    model = keras.Model(inputs, outputs, name="ParkingCNN")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def load_model(path):
    return keras.models.load_model(path, compile=False)


class FastPredictor:
    """Wraps the Keras model in a compiled tf.function for low-latency inference."""

    def __init__(self, model):
        self.model = model
        self._fn = tf.function(lambda x: model(x, training=False), reduce_retracing=True)

    def __call__(self, batch):
        if len(batch) == 0:
            return batch.reshape(0, 2)
        return self._fn(tf.convert_to_tensor(batch)).numpy()
