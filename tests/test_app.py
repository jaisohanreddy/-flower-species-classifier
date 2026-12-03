"""Endpoint tests for the Flask web app (path.py).

A tiny Keras model with the same input and output shape as the real models
is saved to a temporary folder, so the real loading code is exercised
without any trained model or dataset.
"""
import io
import json

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import path as webapp
from predict import CLASSES_PATH, IMG_SIZE

CLASS_NAMES = json.loads(CLASSES_PATH.read_text(encoding="utf-8"))


def save_tiny_model(directory, num_outputs, name="tiny.keras"):
    """Constant-output model: softmax over a bias that favours the last class."""
    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(inputs)
    outputs = tf.keras.layers.Dense(
        num_outputs, activation="softmax",
        kernel_initializer="zeros",
        bias_initializer=tf.keras.initializers.Constant(np.arange(num_outputs, dtype=np.float32)),
    )(x)
    path = directory / name
    tf.keras.Model(inputs, outputs).save(path)
    return path


def png_bytes(size=(40, 30)):
    buffer = io.BytesIO()
    Image.new("RGB", size, (200, 30, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def upload(client, data, filename="flower.png"):
    return client.post("/predict", content_type="multipart/form-data",
                       data={"image": (io.BytesIO(data), filename)})


@pytest.fixture(scope="module")
def model_path(tmp_path_factory):
    return save_tiny_model(tmp_path_factory.mktemp("models"), len(CLASS_NAMES))


@pytest.fixture
def app(model_path):
    app = webapp.create_app(model_path)
    app.config["TESTING"] = True
    return app


@pytest.fixture
def client(app):
    return app.test_client()


# ------------------------------------------------------------------ factory

def test_each_app_has_its_own_model_store(model_path, tmp_path):
    other = webapp.create_app(tmp_path / "other.keras")
    first = webapp.create_app(model_path)
    assert first.extensions["flower_model"] is not other.extensions["flower_model"]
    assert first.extensions["flower_model"].path == model_path


def test_default_model_is_the_fine_tuned_one(monkeypatch):
    monkeypatch.delenv("FLOWER_MODEL", raising=False)
    store = webapp.create_app().extensions["flower_model"]
    assert store.path.name == "flower_mobilenet_finetuned.keras"


def test_flower_model_environment_variable_selects_the_model(monkeypatch):
    monkeypatch.setenv("FLOWER_MODEL", "v2")
    store = webapp.create_app().extensions["flower_model"]
    assert store.path.name == "flower_model_v2.keras"


def test_request_size_limit_is_configured(app):
    assert app.config["MAX_CONTENT_LENGTH"] == webapp.MAX_IMAGE_BYTES + 256 * 1024


# ------------------------------------------------------------------- routes

def test_home_page_is_served_without_loading_the_model(app, client):
    response = client.get("/")
    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert b"/predict" in response.data
    assert app.extensions["flower_model"].model is None


def test_prediction_returns_sorted_scores(client, model_path):
    response = upload(client, png_bytes())
    assert response.status_code == 200
    body = response.get_json()
    scores = [item["score"] for item in body["scores"]]
    assert [item["name"] for item in body["scores"]] == list(reversed(CLASS_NAMES))
    assert scores == sorted(scores, reverse=True)
    assert sum(scores) == pytest.approx(100.0, abs=1e-3)
    assert body["prediction"] == CLASS_NAMES[-1]
    assert body["confidence"] == pytest.approx(scores[0])
    assert body["model"] == model_path.name


def test_model_is_loaded_once_and_reused(app, client):
    assert upload(client, png_bytes()).status_code == 200
    first = app.extensions["flower_model"].model
    assert upload(client, png_bytes((64, 64))).status_code == 200
    assert app.extensions["flower_model"].model is first


def test_missing_image_field_is_rejected(client):
    response = client.post("/predict", content_type="multipart/form-data", data={})
    assert response.status_code == 400
    assert response.get_json() == {"error": "Please select an image."}


def test_empty_filename_is_rejected(client):
    response = upload(client, png_bytes(), filename="")
    assert response.status_code == 400
    assert response.get_json() == {"error": "Please select an image."}


def test_unreadable_file_is_rejected(client):
    response = upload(client, b"this is not an image")
    assert response.status_code == 400
    assert "not a supported image" in response.get_json()["error"]


def test_image_just_over_the_image_limit_is_rejected(client):
    # Fits in the request limit, but the file itself is over 12 MB.
    response = upload(client, b"0" * (webapp.MAX_IMAGE_BYTES + 1))
    assert response.status_code == 413
    assert response.get_json() == {"error": "Image is too large. Maximum size is 12 MB."}


def test_request_over_the_request_limit_is_rejected(client):
    response = upload(client, b"0" * (webapp.MAX_REQUEST_BYTES + 1))
    assert response.status_code == 413
    assert response.get_json() == {"error": "Image is too large. Maximum size is 12 MB."}


def test_missing_model_file_returns_a_clear_error(tmp_path):
    client = webapp.create_app(tmp_path / "missing.keras").test_client()
    response = upload(client, png_bytes())
    assert response.status_code == 500
    assert "Model file not found: missing.keras" in response.get_json()["error"]


def test_model_that_does_not_match_classes_json_is_refused(tmp_path):
    wrong = save_tiny_model(tmp_path, len(CLASS_NAMES) + 1, name="wrong.keras")
    client = webapp.create_app(wrong).test_client()
    response = upload(client, png_bytes())
    assert response.status_code == 500
    assert "outputs but classes.json lists" in response.get_json()["error"]


def test_get_on_predict_is_not_allowed(client):
    assert client.get("/predict").status_code == 405
