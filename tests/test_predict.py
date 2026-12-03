"""Unit tests for predict.prepare_image and predict.rank_scores.

Every test image is generated in memory, so no dataset or trained model is
needed.
"""
import io

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from predict import IMG_SIZE, prepare_image, rank_scores

# Errors that predict.main() treats as "not a readable image".
READ_ERRORS = (UnidentifiedImageError, OSError, SyntaxError, ValueError,
               tf.errors.InvalidArgumentError)

RED, BLUE = (220, 20, 20), (20, 20, 220)


def encode(image, fmt, **kwargs):
    buffer = io.BytesIO()
    image.save(buffer, format=fmt, **kwargs)
    return buffer.getvalue()


def solid(color, size=(64, 48), mode="RGB"):
    return Image.new(mode, size, color)


def two_halves(size=(200, 100)):
    """Left half red, right half blue."""
    image = Image.new("RGB", size, BLUE)
    image.paste(RED, (0, 0, size[0] // 2, size[1]))
    return image


def dominant(pixel):
    return "red" if pixel[0] > pixel[2] else "blue"


# ---------------------------------------------------------------- shape/range

@pytest.mark.parametrize("fmt", ["JPEG", "PNG", "BMP", "GIF", "WEBP"])
def test_output_shape_dtype_and_raw_pixel_range(fmt):
    batch = prepare_image(encode(two_halves(), fmt))
    assert batch.shape == (1, *IMG_SIZE, 3)
    assert batch.dtype == np.float32
    # Pixels must stay in 0-255: scaling is done inside each model.
    assert batch.min() >= 0.0 and batch.max() <= 255.0
    assert batch.max() > 1.0


@pytest.mark.parametrize("fmt", ["PNG", "WEBP"])
def test_lossless_solid_colour_is_preserved(fmt):
    kwargs = {"lossless": True} if fmt == "WEBP" else {}
    batch = prepare_image(encode(solid(RED), fmt, **kwargs))
    np.testing.assert_allclose(batch[0], np.broadcast_to(RED, (*IMG_SIZE, 3)), atol=0.5)


@pytest.mark.parametrize("mode, color", [("L", 128), ("RGBA", (*RED, 128)), ("P", 3)])
def test_non_rgb_modes_become_three_channels(mode, color):
    batch = prepare_image(encode(solid(color, mode=mode), "PNG"))
    assert batch.shape == (1, *IMG_SIZE, 3)


# ------------------------------------------------- same decoding as training

def test_jpeg_matches_training_pipeline_exactly():
    """Without an EXIF rotation, prediction must decode and resize exactly
    like the training pipeline (tf.io.decode_image + tf.image.resize)."""
    rng = np.random.default_rng(0)
    noisy = Image.fromarray(rng.integers(0, 256, (90, 140, 3), dtype=np.uint8))
    data = encode(noisy, "JPEG", quality=90)
    expected = tf.image.resize(
        tf.io.decode_image(data, channels=3, expand_animations=False), IMG_SIZE
    ).numpy()
    np.testing.assert_array_equal(prepare_image(data)[0], expected)


# ------------------------------------------------------------ EXIF rotation

def test_without_exif_orientation_left_is_red():
    batch = prepare_image(encode(two_halves(), "JPEG", quality=95))[0]
    assert dominant(batch[64, 5]) == "red"
    assert dominant(batch[64, -6]) == "blue"


def test_exif_orientation_is_applied():
    """Orientation 6 means the photo must be rotated 90 degrees clockwise to
    be displayed upright, so the red left half ends up at the top."""
    exif = Image.Exif()
    exif[0x0112] = 6
    data = encode(two_halves(), "JPEG", quality=95, exif=exif.tobytes())
    batch = prepare_image(data)[0]
    assert dominant(batch[5, 64]) == "red"
    assert dominant(batch[-6, 64]) == "blue"


# -------------------------------------------------------- unreadable inputs

@pytest.mark.parametrize("data", [
    b"",
    b"this is not an image",
    b"\x89PNG\r\n\x1a\n" + b"\x00" * 40,
])
def test_unreadable_bytes_raise_a_read_error(data):
    with pytest.raises(READ_ERRORS):
        prepare_image(data)


def test_truncated_png_raises_a_read_error():
    data = encode(two_halves(), "PNG")
    with pytest.raises(READ_ERRORS):
        prepare_image(data[: len(data) // 2])


# ------------------------------------------------------------- rank_scores

class StubModel:
    """Minimal stand-in exposing the predict() call used by rank_scores."""

    def __init__(self, probabilities):
        self.probabilities = np.asarray([probabilities], dtype=np.float32)
        self.calls = []

    def predict(self, batch, verbose=0):
        self.calls.append((batch, verbose))
        return self.probabilities


def test_rank_scores_sorts_descending_and_keeps_names_paired():
    names = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
    model = StubModel([0.05, 0.10, 0.60, 0.05, 0.20])
    ranked = rank_scores(model, names, np.zeros((1, *IMG_SIZE, 3), np.float32))
    assert [n for n, _ in ranked] == ["rose", "tulip", "dandelion", "daisy", "sunflower"]
    assert dict(ranked)["rose"] == pytest.approx(0.60)
    assert all(isinstance(score, float) for _, score in ranked)
    assert sum(score for _, score in ranked) == pytest.approx(1.0)


def test_rank_scores_passes_the_batch_through_without_verbose_output():
    batch = np.ones((1, *IMG_SIZE, 3), np.float32)
    model = StubModel([0.5, 0.5])
    rank_scores(model, ["a", "b"], batch)
    assert model.calls[0][0] is batch
    assert model.calls[0][1] == 0
