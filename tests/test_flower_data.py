"""Tests for flower_data: image discovery, the stratified split and the
tf.data pipeline.

Most tests build a small synthetic dataset in a temporary folder. The last
test checks the real dataset against the test-set fingerprint recorded in
results/evaluation_cnn.json and is skipped when the dataset is not present.
"""
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import flower_data
import predict
from flower_data import IMG_SIZE, discover_images, load_split, make_dataset, split_dataset

PROJECT = Path(__file__).resolve().parents[1]
CLASSES = ["alpha", "beta", "gamma"]
PER_CLASS = 20


def write_image(path, value, size=(48, 32), fmt="PNG"):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (value, value // 2, 255 - value)).save(path, format=fmt)


@pytest.fixture
def dataset(tmp_path):
    """3 classes x 20 readable images, plus files that must be ignored."""
    root = tmp_path / "flowers"
    for c, name in enumerate(CLASSES):
        for i in range(PER_CLASS):
            sub = "nested/" if i % 5 == 0 else ""      # subfolders are included
            write_image(root / name / f"{sub}{i:02d}.png", (c * 80 + i) % 256)
        (root / name / "notes.txt").write_text("not an image")   # wrong extension
    (root / "beta" / "broken.jpg").write_bytes(b"not really a jpeg")  # unreadable
    (root / "stray.png").write_bytes(b"")                    # file at top level
    return root


# --------------------------------------------------------------- discovery

def test_discovery_uses_sorted_folder_names_as_classes(dataset):
    names, paths, labels = discover_images(dataset)
    assert names == CLASSES
    assert len(paths) == len(CLASSES) * PER_CLASS
    assert labels.dtype == np.int32
    for path, label in zip(paths, labels):
        assert Path(path).relative_to(dataset).parts[0] == CLASSES[label]


def test_discovery_includes_subfolders_and_skips_bad_files(dataset, capsys):
    _, paths, _ = discover_images(dataset)
    found = {Path(p).name for p in paths}
    assert sum("nested" in p for p in paths) == len(CLASSES) * (PER_CLASS // 5)
    assert "notes.txt" not in found and "broken.jpg" not in found
    assert "Skipping unreadable image" in capsys.readouterr().out


def test_discovery_needs_at_least_two_class_folders(tmp_path):
    write_image(tmp_path / "only" / "a.png", 10)
    with pytest.raises(RuntimeError, match="Expected class folders"):
        discover_images(tmp_path)


def test_discovery_fails_when_no_image_is_readable(tmp_path):
    for name in CLASSES:
        (tmp_path / name).mkdir()
        (tmp_path / name / "x.jpg").write_bytes(b"nope")
    with pytest.raises(RuntimeError, match="No readable images"):
        discover_images(tmp_path)


# ------------------------------------------------------------------- split

def test_split_is_70_15_15_stratified_disjoint_and_complete(dataset):
    _, paths, labels = discover_images(dataset)
    (tr_p, tr_y), (va_p, va_y), (te_p, te_y) = split_dataset(paths, labels)
    assert (len(tr_p), len(va_p), len(te_p)) == (42, 9, 9)
    for part in (tr_y, va_y, te_y):
        counts = Counter(part.tolist())
        assert set(counts) == {0, 1, 2}
        assert max(counts.values()) - min(counts.values()) <= 1
    all_paths = [*tr_p, *va_p, *te_p]
    assert len(set(all_paths)) == len(all_paths)
    assert sorted(all_paths) == sorted(paths)
    # Each label still belongs to its own path after splitting.
    lookup = dict(zip(paths, labels))
    for p, y in zip([*tr_p, *va_p, *te_p], [*tr_y, *va_y, *te_y]):
        assert lookup[p] == y


def test_split_is_deterministic_for_a_seed(dataset):
    _, paths, labels = discover_images(dataset)
    first = split_dataset(paths, labels)
    second = split_dataset(paths, labels)
    for (p1, y1), (p2, y2) in zip(first, second):
        assert list(p1) == list(p2) and list(y1) == list(y2)


def test_split_depends_on_the_seed(dataset):
    _, paths, labels = discover_images(dataset)
    _, _, (test_a, _) = split_dataset(paths, labels, seed=42)
    _, _, (test_b, _) = split_dataset(paths, labels, seed=7)
    assert set(test_a) != set(test_b)


def test_load_split_combines_discovery_and_split(dataset):
    names, *parts = load_split(dataset)
    _, paths, labels = discover_images(dataset)
    expected = split_dataset(paths, labels)
    assert names == CLASSES
    for (p1, y1), (p2, y2) in zip(parts, expected):
        assert list(p1) == list(p2) and list(y1) == list(y2)


# ---------------------------------------------------------------- pipeline

def test_pipeline_keeps_order_size_and_raw_pixels_without_augmentation(dataset):
    _, paths, labels = discover_images(dataset)
    images, ys = [], []
    for batch_images, batch_labels in make_dataset(paths, labels):
        assert batch_images.shape[1:] == (*IMG_SIZE, 3)
        assert batch_images.dtype == tf.float32
        images.append(batch_images.numpy())
        ys.extend(batch_labels.numpy().tolist())
    images = np.concatenate(images)
    assert ys == labels.tolist()                       # order is kept
    assert images.min() >= 0 and images.max() <= 255 and images.max() > 1
    first = tf.image.resize(np.asarray(Image.open(paths[0]).convert("RGB")), IMG_SIZE)
    np.testing.assert_allclose(images[0], first.numpy(), atol=1e-4)


def test_pipeline_uses_batches_of_32(dataset):
    _, paths, labels = discover_images(dataset)
    sizes = [int(b[0].shape[0]) for b in make_dataset(paths, labels)]
    assert sizes == [32, 28]


def test_augmentation_is_applied_and_images_are_shuffled(dataset):
    _, paths, labels = discover_images(dataset)
    marker = lambda images, training: images + 1000.0   # noqa: E731
    seen = []
    for batch_images, batch_labels in make_dataset(paths, labels, augmentation=marker):
        assert batch_images.numpy().min() >= 1000.0
        seen.extend(batch_labels.numpy().tolist())
    assert sorted(seen) == sorted(labels.tolist())
    assert seen != labels.tolist()


def test_training_image_loading_matches_prediction_preprocessing(tmp_path):
    """A JPEG must give the same input in training as in predict.py."""
    rng = np.random.default_rng(1)
    path = tmp_path / "photo.jpg"
    Image.fromarray(rng.integers(0, 256, (70, 110, 3), dtype=np.uint8)).save(path, quality=90)
    image, _ = flower_data.load_image(str(path), 0)
    np.testing.assert_array_equal(image.numpy(), predict.prepare_image(path.read_bytes())[0])


def test_image_size_is_the_same_everywhere():
    assert predict.IMG_SIZE == flower_data.IMG_SIZE


def test_scripts_reexport_the_shared_functions():
    import train
    import train_mobilenet
    assert train_mobilenet.load_split is flower_data.load_split
    assert train_mobilenet.make_dataset is flower_data.make_dataset
    assert (train.SEED, train.IMG_SIZE, train.DATA_DIR) == (
        flower_data.SEED, flower_data.IMG_SIZE, flower_data.DATA_DIR)


# ------------------------------------------- regression on the real dataset

def real_dataset_present():
    """True only if every class folder listed in classes.json exists and holds
    at least one image. A fresh clone has data/flowers/ with just README.txt."""
    names = json.loads((PROJECT / "classes.json").read_text())
    folders = [flower_data.DATA_DIR / name for name in names]
    return all(
        folder.is_dir() and any(p.suffix.lower() in flower_data.IMAGE_EXTENSIONS
                                for p in folder.rglob("*"))
        for folder in folders
    )


@pytest.mark.skipif(not real_dataset_present(), reason="dataset not downloaded")
def test_real_test_split_matches_recorded_fingerprint():
    record = json.loads((PROJECT / "results" / "evaluation_cnn.json").read_text())["test_set"]
    names, (tr_p, _), (va_p, _), (te_p, te_y) = load_split()
    rel = sorted(str(Path(p).relative_to(PROJECT)) for p in te_p)
    assert hashlib.sha256("\n".join(rel).encode()).hexdigest() == record["paths_sha256"]
    assert {n: int(np.sum(te_y == i)) for i, n in enumerate(names)} == record["per_class"]
    assert (len(tr_p), len(va_p), len(te_p)) == (3021, 648, 648)
