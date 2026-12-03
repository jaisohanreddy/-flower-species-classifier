"""Evaluate the two saved CNN models on the held-out test split (evaluation only).

No training, fine-tuning or saving of models happens here. The test split is
rebuilt with the same seed-42 stratified 70/15/15 procedure used by train.py
and train_mobilenet.py, and the script stops if it does not match the
648-image test set used for the MobileNetV2 results.

Both CNNs take 128x128 RGB images with raw 0-255 pixel values; rescaling to
0-1 is the first layer inside each model.

Usage:
    python evaluate_cnn.py
Outputs (never overwritten):
    results/evaluation_cnn.json
    results/classification_report_cnn_baseline.txt
    results/classification_report_cnn_v2.txt
"""
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn
import tensorflow as tf
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split

from train import IMG_SIZE, SEED
from train_mobilenet import load_split

BASE_DIR = Path(__file__).resolve().parent
RESULTS = BASE_DIR / "results"
MODELS = {
    "cnn_baseline": BASE_DIR / "flower_model.keras",
    "cnn_v2": BASE_DIR / "flower_model_v2.keras",
}
EXPECTED_TEST_SIZE = 648
# Per-class test support in the saved MobileNetV2 classification reports.
EXPECTED_SUPPORT = {"daisy": 115, "dandelion": 158, "rose": 117, "sunflower": 110, "tulip": 148}
BATCH_SIZE = 32


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def independent_split(class_names):
    """Rebuild the split from scratch using the logic in train.py."""
    data_dir = BASE_DIR / "data" / "flowers"
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    paths, labels = [], []
    for label, folder in enumerate(sorted(p for p in data_dir.iterdir() if p.is_dir())):
        assert folder.name == class_names[label]
        for path in folder.rglob("*"):
            if path.suffix.lower() not in exts:
                continue
            try:
                tf.keras.utils.load_img(path).close()
            except Exception:
                continue
            paths.append(str(path))
            labels.append(label)
    paths, labels = np.asarray(paths), np.asarray(labels, dtype=np.int32)
    _, rem_p, _, rem_y = train_test_split(paths, labels, test_size=0.30, stratify=labels, random_state=SEED)
    _, test_p, _, test_y = train_test_split(rem_p, rem_y, test_size=0.50, stratify=rem_y, random_state=SEED)
    return test_p, test_y


def make_test_dataset(paths, labels):
    def load(path, label):
        image = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        image.set_shape([None, None, 3])
        return tf.image.resize(image, IMG_SIZE), label

    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)


def main():
    outputs = [RESULTS / "evaluation_cnn.json", RESULTS / "classification_report_cnn_baseline.txt",
               RESULTS / "classification_report_cnn_v2.txt"]
    if any(p.exists() for p in outputs):
        sys.exit("Results already exist - refusing to overwrite.")

    class_names, _, _, (test_p, test_y) = load_split()
    alt_p, alt_y = independent_split(class_names)

    # ---- the test split must match the MobileNetV2 test set exactly ----
    problems = []
    if len(test_p) != EXPECTED_TEST_SIZE:
        problems.append(f"test size {len(test_p)} != {EXPECTED_TEST_SIZE}")
    if list(test_p) != list(alt_p) or list(test_y) != list(alt_y):
        problems.append("independent rebuild of the split differs from train_mobilenet.load_split()")
    support = {name: int(np.sum(test_y == i)) for i, name in enumerate(class_names)}
    if support != EXPECTED_SUPPORT:
        problems.append(f"per-class support {support} != {EXPECTED_SUPPORT}")
    if problems:
        sys.exit("STOP - test set equivalence not established:\n  " + "\n  ".join(problems))
    rel = sorted(str(Path(p).relative_to(BASE_DIR)) for p in test_p)
    test_fingerprint = hashlib.sha256("\n".join(rel).encode()).hexdigest()

    test_ds = make_test_dataset(test_p, test_y)
    RESULTS.mkdir(exist_ok=True)
    summary = {
        "test_set": {"images": len(test_p), "per_class": support, "paths_sha256": test_fingerprint,
                     "split": "seed 42, stratified 70/15/15 (train/val/test)",
                     "matches_mobilenetv2_test_set": True},
        "environment": {"python": platform.python_version(), "tensorflow": tf.__version__,
                        "numpy": np.__version__, "scikit-learn": sklearn.__version__},
        "models": {},
    }
    for key, path in MODELS.items():
        before = sha256(path)
        model = tf.keras.models.load_model(path)
        if tuple(model.input_shape[1:]) != (*IMG_SIZE, 3):
            sys.exit(f"STOP - {path.name} expects input {model.input_shape}, not {(*IMG_SIZE, 3)}")
        first = model.layers[0]
        if not isinstance(first, tf.keras.layers.Rescaling) or abs(float(first.scale) - 1 / 255) > 1e-9:
            sys.exit(f"STOP - {path.name} does not start with Rescaling(1/255); preprocessing assumption invalid")
        model.compile(loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        loss, acc = model.evaluate(test_ds, verbose=0)
        pred = np.argmax(model.predict(test_ds, verbose=0), axis=1)
        report = classification_report(test_y, pred, labels=list(range(len(class_names))),
                                       target_names=class_names, digits=3, zero_division=0)
        macro_f1 = f1_score(test_y, pred, average="macro")
        if sha256(path) != before:
            sys.exit(f"STOP - {path.name} changed during evaluation")
        summary["models"][path.name] = {"test_accuracy": round(float(acc), 4), "test_loss": round(float(loss), 4),
                                        "test_macro_f1": round(float(macro_f1), 4), "model_sha256": before}
        (RESULTS / f"classification_report_{key}.txt").write_text(
            f"{path.name} - test set ({len(test_p)} images, seed-42 stratified split)\n"
            f"Test accuracy: {acc:.4f}\nTest loss: {loss:.4f}\nTest macro F1: {macro_f1:.4f}\n\n{report}",
            encoding="utf-8")
        print(f"{path.name}: accuracy {acc:.4f}, loss {loss:.4f}, macro F1 {macro_f1:.4f}")
    (RESULTS / "evaluation_cnn.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
