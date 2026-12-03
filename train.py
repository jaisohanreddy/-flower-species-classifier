import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
EPOCHS = 50
# Augmented training is noisier and improves more slowly, so EarlyStopping
# gets more epochs to see an improvement before it stops training.
EARLY_STOPPING_PATIENCE = 8
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "flowers"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

# The improved model is saved separately so the original flower_model.keras
# is never overwritten. Rename it only after you have verified it.
MODEL_OUT = BASE_DIR / "flower_model_v2.keras"
CLASSES_OUT = BASE_DIR / "classes.json"
HISTORY_OUT = BASE_DIR / "training_history_v2.png"

random.seed(SEED)
np.random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


def build_augmentation():
    """Random transformations that are applied to training images only.

    Each one produces a realistic variation of a flower photo, so the model
    learns the flower itself instead of memorising particular pixels.
    """
    return tf.keras.Sequential([
        # Mirror images left/right. Flowers look the same when mirrored.
        tf.keras.layers.RandomFlip("horizontal", seed=SEED),
        # Rotate by up to ±10% of a full turn (about ±36 degrees).
        tf.keras.layers.RandomRotation(0.1, seed=SEED),
        # Zoom in or out by up to 15%, so flower size and framing vary.
        tf.keras.layers.RandomZoom(0.15, seed=SEED),
        # Shift the image by up to 10% vertically and horizontally.
        tf.keras.layers.RandomTranslation(0.1, 0.1, seed=SEED),
        # Change contrast by up to 15% to simulate different lighting.
        tf.keras.layers.RandomContrast(0.15, seed=SEED),
    ], name="data_augmentation")


def main():
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_DIR.resolve()}\n"
            "Download and extract Flowers Recognition, then place the five "
            "class folders inside data/flowers/."
        )

    class_dirs = sorted(p for p in DATA_DIR.iterdir() if p.is_dir())
    class_names = [p.name for p in class_dirs]
    if len(class_names) < 2:
        raise RuntimeError(
            "Expected class folders directly inside data/flowers/. "
            "For example: data/flowers/daisy, dandelion, rose, sunflower, tulip."
        )

    paths, labels = [], []
    for label, folder in enumerate(class_dirs):
        for path in folder.rglob("*"):
            if path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                # Verify that the file is a readable image before adding it.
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

    print("\nClasses and image counts:")
    for i, name in enumerate(class_names):
        print(f"  {name}: {int(np.sum(labels == i))}")

    # 70% training, 15% validation, 15% testing.
    train_p, remaining_p, train_y, remaining_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=SEED
    )
    val_p, test_p, val_y, test_y = train_test_split(
        remaining_p, remaining_y, test_size=0.50,
        stratify=remaining_y, random_state=SEED
    )

    def load_image(path, label):
        raw = tf.io.read_file(path)
        image = tf.io.decode_image(raw, channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, IMG_SIZE)
        return image, label

    augmentation = build_augmentation()

    def make_dataset(image_paths, image_labels, training=False):
        ds = tf.data.Dataset.from_tensor_slices((image_paths, image_labels))
        ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            ds = ds.shuffle(len(image_paths), seed=SEED)
        ds = ds.batch(BATCH_SIZE)
        if training:
            # Augmentation is applied only to the training data. It runs again
            # every epoch, so the model sees a new variation of each image
            # each time. Validation and test images are never changed.
            ds = ds.map(
                lambda images, y: (augmentation(images, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )
        return ds.prefetch(tf.data.AUTOTUNE)

    train_ds = make_dataset(train_p, train_y, training=True)
    val_ds = make_dataset(val_p, val_y)
    test_ds = make_dataset(test_p, test_y)

    # The architecture is the same as the original model, so the saved
    # model has the same input (128x128 RGB, pixel values 0-255) and output
    # (5 softmax scores). predict.py and path.py work with it as before.
    num_classes = len(class_names)
    model = tf.keras.Sequential([
        tf.keras.Input(shape=(*IMG_SIZE, 3)),
        tf.keras.layers.Rescaling(1.0 / 255),
        tf.keras.layers.Conv2D(32, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(64, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Conv2D(128, 3, activation="relu"),
        tf.keras.layers.MaxPooling2D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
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
    print("\nClassification report:")
    print(classification_report(
        test_y, predictions,
        labels=list(range(num_classes)),
        target_names=class_names,
        zero_division=0,
    ))

    model.save(MODEL_OUT)
    print(f"\nSaved {MODEL_OUT.name}")

    # Write classes.json only if it is missing or different. The class names
    # come from the sorted folder names, so they normally match.
    existing = None
    if CLASSES_OUT.is_file():
        with CLASSES_OUT.open(encoding="utf-8") as file:
            existing = json.load(file)
    if existing == class_names:
        print(f"{CLASSES_OUT.name} already matches the class folders")
    else:
        target = CLASSES_OUT if existing is None else BASE_DIR / "classes_v2.json"
        with target.open("w", encoding="utf-8") as file:
            json.dump(class_names, file, indent=2)
        print(f"Saved {target.name}")

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")
    plt.title("Accuracy")
    plt.xlabel("Epoch")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")
    plt.title("Loss")
    plt.xlabel("Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(HISTORY_OUT, dpi=150)
    print(f"Saved {HISTORY_OUT.name}")
    plt.show()


if __name__ == "__main__":
    main()
