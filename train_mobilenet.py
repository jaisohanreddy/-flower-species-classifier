"""Transfer learning experiment: ImageNet-pretrained MobileNetV2 (phase 1).

The pretrained MobileNetV2 base is frozen and only a new classification head
is trained. The data split, seed, image size and training-only augmentation
are the same as the V2 CNN in train.py, so the test results can be compared
directly.

Outputs (V1/V2 files are never touched):
    flower_mobilenet.keras
    training_history_mobilenet.png
    classification_report_mobilenet.txt
"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

# Reuse the exact settings and augmentation from the V2 CNN so the only
# difference between the experiments is the model. Importing train.py also
# sets the same random seeds; it does not start training.
from train import (
    BATCH_SIZE,
    DATA_DIR,
    IMAGE_EXTENSIONS,
    IMG_SIZE,
    SEED,
    build_augmentation,
)

EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 1e-3
BASE_DIR = Path(__file__).resolve().parent
MODEL_OUT = BASE_DIR / "flower_mobilenet.keras"
HISTORY_OUT = BASE_DIR / "training_history_mobilenet.png"
REPORT_OUT = BASE_DIR / "classification_report_mobilenet.txt"
CLASSES_PATH = BASE_DIR / "classes.json"

tf.keras.utils.set_random_seed(SEED)


def load_split():
    """Find images and make the same 70/15/15 split as train.py.

    The file discovery order, seed and split calls are identical to
    train.py, so the training, validation and test images are the same.
    """
    class_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    class_names = [p.name for p in class_dirs]
    if len(class_names) < 2:
        raise RuntimeError("Expected class folders directly inside data/flowers/.")

    paths, labels = [], []
    for label, folder in enumerate(class_dirs):
        for path in folder.rglob("*"):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                image = tf.keras.utils.load_img(path)
                image.close()
                paths.append(str(path))
                labels.append(label)
            except Exception as exc:
                print(f"Skipping unreadable image: {path} ({exc})")

    paths = np.asarray(paths)
    labels = np.asarray(labels, dtype=np.int32)
    if len(paths) == 0:
        raise RuntimeError("No readable images found in the dataset folders.")

    train_p, remaining_p, train_y, remaining_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    val_p, test_p, val_y, test_y = train_test_split(
        remaining_p, remaining_y, test_size=0.50,
        stratify=remaining_y, random_state=SEED
    )
    return class_names, (train_p, train_y), (val_p, val_y), (test_p, test_y)


def make_dataset(image_paths, image_labels, augmentation=None):
    """Build a tf.data pipeline. Only pass `augmentation` for training data."""

    def load_image(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        return image, label

    ds = tf.data.Dataset.from_tensor_slices((image_paths, image_labels))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augmentation is not None:
        ds = ds.shuffle(len(image_paths), seed=SEED)
    ds = ds.batch(BATCH_SIZE)
    if augmentation is not None:
        ds = ds.map(
            lambda images, y: (augmentation(images, training=True), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
    return ds.prefetch(tf.data.AUTOTUNE)


def build_model(num_classes):
    """Frozen MobileNetV2 base and a small, trainable classification head.

    Input: 128x128 RGB images with pixel values 0-255, the same input as the
    V1/V2 models, so predict.py and path.py can use it later without changes.
    """
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,       # drop the 1000-class ImageNet classifier
        weights="imagenet",      # downloaded once to ~/.keras/models
    )
    base.trainable = False       # phase 1: keep pretrained features fixed

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    # MobileNetV2 was trained on pixels scaled to [-1, 1]. This is the same
    # formula as mobilenet_v2.preprocess_input (x / 127.5 - 1), written as a
    # built-in layer so it is saved inside the model and the file loads
    # without custom code.
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inputs)
    # training=False keeps BatchNormalization layers in inference mode, which
    # matters later if the base is unfrozen for fine-tuning.
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(num_classes, activation="softmax")(x)
    return tf.keras.Model(inputs, outputs, name="flower_mobilenetv2")


def save_history_plot(history):
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Accuracy (MobileNetV2)")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title("Loss (MobileNetV2)")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HISTORY_OUT, dpi=150)
    print(f"Saved {HISTORY_OUT.name}")
    plt.show()


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(f"Dataset folder not found: {DATA_DIR.resolve()}")

    class_names, (train_p, train_y), (val_p, val_y), (test_p, test_y) = load_split()
    print(f"\nSplit sizes: train={len(train_p)}, val={len(val_p)}, test={len(test_p)}")

    # predict.py and path.py read labels from classes.json, so the model's
    # output order must match it. It is checked here and never overwritten.
    if CLASSES_PATH.is_file():
        with CLASSES_PATH.open(encoding="utf-8") as file:
            if json.load(file) != class_names:
                raise RuntimeError(
                    "classes.json does not match the dataset folders. "
                    "Check it before training."
                )

    train_ds = make_dataset(train_p, train_y, augmentation=build_augmentation())
    val_ds = make_dataset(val_p, val_y)
    test_ds = make_dataset(test_p, test_y)

    model = build_model(len(class_names))
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
        )
    ]
    history = model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks
    )

    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    print(f"\nTest accuracy: {test_accuracy:.3f}")
    print(f"Test loss: {test_loss:.3f}")

    probabilities = model.predict(test_ds, verbose=0)
    predictions = np.argmax(probabilities, axis=1)
    report = classification_report(
        test_y, predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=3,
        zero_division=0,
    )
    print("\nClassification report:")
    print(report)
    with REPORT_OUT.open("w", encoding="utf-8") as file:
        file.write("MobileNetV2 (frozen base), test set\n")
        file.write(f"Test accuracy: {test_accuracy:.4f}\n")
        file.write(f"Test loss: {test_loss:.4f}\n\n")
        file.write(report)
    print(f"Saved {REPORT_OUT.name}")

    model.save(MODEL_OUT)
    print(f"Saved {MODEL_OUT.name}")

    save_history_plot(history)


if __name__ == "__main__":
    main()
