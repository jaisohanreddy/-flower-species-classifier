"""Dataset discovery, the train/validation/test split and the tf.data pipeline.

Every training and evaluation script uses these functions, so all models
see exactly the same images in each split and the same preprocessing:
decode to RGB, resize to 128x128 (bilinear), pixel values kept in 0-255.
Scaling happens inside each model.
"""
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.model_selection import train_test_split

SEED = 42
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "flowers"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def discover_images(data_dir=DATA_DIR):
    """Find readable images in data_dir/<class name>/ (subfolders included).

    Returns (class_names, paths, labels). Class names are the sorted folder
    names and labels are their indices. Unreadable files are skipped with a
    message.
    """
    data_dir = Path(data_dir)
    class_dirs = sorted(p for p in data_dir.iterdir() if p.is_dir())
    class_names = [p.name for p in class_dirs]
    if len(class_names) < 2:
        raise RuntimeError(
            f"Expected class folders directly inside {data_dir}. "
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
    return class_names, paths, labels


def split_dataset(paths, labels, seed=SEED):
    """Stratified 70/15/15 split into train, validation and test.

    Returns ((train_paths, train_labels), (val_paths, val_labels),
    (test_paths, test_labels)).
    """
    train_p, remaining_p, train_y, remaining_y = train_test_split(
        paths, labels, test_size=0.30, stratify=labels, random_state=seed
    )
    val_p, test_p, val_y, test_y = train_test_split(
        remaining_p, remaining_y, test_size=0.50,
        stratify=remaining_y, random_state=seed
    )
    return (train_p, train_y), (val_p, val_y), (test_p, test_y)


def load_split(data_dir=DATA_DIR, seed=SEED):
    """Discover the images and split them.

    Returns (class_names, (train_p, train_y), (val_p, val_y), (test_p, test_y)).
    """
    class_names, paths, labels = discover_images(data_dir)
    return (class_names, *split_dataset(paths, labels, seed))


def load_image(path, label):
    """Decode an image file to RGB and resize it; pixels stay in 0-255."""
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    return image, label


def make_dataset(image_paths, image_labels, augmentation=None):
    """Build a batched tf.data pipeline.

    Pass `augmentation` (a Keras layer or model) for training data only:
    the images are then shuffled and the augmentation is applied to every
    batch, so each epoch sees new variations. Without it, the order of the
    images is kept and they are not changed.
    """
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
