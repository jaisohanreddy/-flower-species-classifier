"""Endpoint contract for the inference API.

Stand-in pipelines are injected, so these tests exercise the real request
handling, schemas and error mapping without any weights.
"""
import io
import json

import numpy as np
import pytest
from api_stubs import (
    FIVE_PROBS,
    GATE_T,
    KNOWN5_CLASSES,
    P_OTHER_T,
    SPECIALIST6_CLASSES,
    SPECIES_PROBS,
    UNKNOWN_PROBS,
    StubModel,
    StubStage3System,
    make_ready,
    stage3_decision,
)
from PIL import Image

import open_set as osr
from api import config
from api.app import create_app
from api.pipelines import (
    AugmentedCnnPipeline,
    Registry,
    Specialist6Pipeline,
    Stage3MobileNetPipeline,
)

ENDPOINT = "/api/predict"


def png_bytes(size=(40, 30), colour=(200, 30, 30), fmt="PNG"):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format=fmt)
    return buffer.getvalue()


def build_registry(gate_score=0.97, probs=SPECIES_PROBS, decision=osr.SUPPORTED):
    return Registry([
        make_ready(Specialist6Pipeline.for_testing(
            gate=StubModel([[gate_score]]), model=StubModel([probs]),
            class_names=SPECIALIST6_CLASSES, gate_threshold=GATE_T,
            p_other_threshold=P_OTHER_T)),
        make_ready(Stage3MobileNetPipeline.for_testing(
            StubStage3System(stage3_decision(decision)))),
        make_ready(AugmentedCnnPipeline.for_testing(
            StubModel([FIVE_PROBS]), KNOWN5_CLASSES)),
    ])


@pytest.fixture
def registry():
    return build_registry()


@pytest.fixture
def client(registry):
    app = create_app(registry=registry, prepare=False)
    app.config["TESTING"] = True
    return app.test_client()


def upload(client, data=None, filename="flower.png", pipeline=None, content_type="image/png"):
    payload = {"image": (io.BytesIO(png_bytes() if data is None else data),
                         filename, content_type)}
    if pipeline is not None:
        payload["pipeline"] = pipeline
    return client.post(ENDPOINT, content_type="multipart/form-data", data=payload)


# ------------------------------------------------------------ happy paths

def test_default_pipeline_is_specialist6_when_none_is_given(client):
    body = upload(client).get_json()
    assert body["pipeline"] == config.SPECIALIST6
    assert body["display_name"] == "Specialist6"
    assert body["outcome"] == config.OUTCOME_SPECIES
    assert body["species"] == "rose"


@pytest.mark.parametrize("pipeline_id, display, n_scores", [
    (config.SPECIALIST6, "Specialist6", 6),
    (config.STAGE3_MOBILENET, "Fine-tuned MobileNetV2", 5),
    (config.AUGMENTED_CNN, "Augmented CNN (five-class baseline)", 5),
])
def test_each_pipeline_answers_with_its_own_identity(client, pipeline_id, display, n_scores):
    body = upload(client, pipeline=pipeline_id).get_json()
    assert body["pipeline"] == pipeline_id
    assert body["display_name"] == display
    assert len(body["class_scores"]) == n_scores
    assert "Stage" not in body["display_name"]


def test_response_carries_the_full_envelope(client):
    body = upload(client).get_json()
    for field in ("request_id", "pipeline", "display_name", "rejection_capable",
                  "outcome", "outcome_explanation", "species", "class_scores",
                  "decision_path", "thresholds", "provenance", "disclosures",
                  "timing_ms"):
        assert field in body, field
    assert body["provenance"]["seed"] == 42
    assert body["provenance"]["other_index"] == 5
    assert body["thresholds"]["p_other"] == P_OTHER_T
    assert set(body["timing_ms"]) == {"preprocess", "inference"}


def test_specialist6_gate_rejection_returns_an_empty_class_scores_array(registry):
    app = create_app(registry=build_registry(gate_score=0.01), prepare=False)
    body = upload(app.test_client()).get_json()
    assert body["outcome"] == config.OUTCOME_NON_FLOWER
    assert body["class_scores"] == []
    assert len(body["decision_path"]) == 1


def test_unknown_flower_explanations_differ_between_the_two_rejecting_pipelines():
    four = create_app(registry=build_registry(probs=UNKNOWN_PROBS), prepare=False)
    three = create_app(registry=build_registry(decision=osr.UNKNOWN_FLOWER), prepare=False)
    a = upload(four.test_client(), pipeline=config.SPECIALIST6).get_json()
    b = upload(three.test_client(), pipeline=config.STAGE3_MOBILENET).get_json()
    assert a["outcome"] == b["outcome"] == config.OUTCOME_UNKNOWN_FLOWER
    assert a["outcome_explanation"] != b["outcome_explanation"]


@pytest.mark.parametrize("fmt, filename, content_type", [
    ("PNG", "a.png", "image/png"),
    ("JPEG", "a.jpg", "image/jpeg"),
    ("WEBP", "a.webp", "image/webp"),
])
def test_accepted_media_types(client, fmt, filename, content_type):
    response = upload(client, png_bytes(fmt=fmt), filename=filename, content_type=content_type)
    assert response.status_code == 200


def test_extension_fallback_when_no_mime_type_is_supplied(client):
    response = upload(client, filename="a.png", content_type="application/octet-stream")
    assert response.status_code == 200


# --------------------------------------------------------------- client errors

def test_missing_image_field_is_rejected(client):
    response = client.post(ENDPOINT, content_type="multipart/form-data", data={})
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "image_missing"


def test_empty_filename_is_rejected(client):
    response = upload(client, filename="")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "image_missing"


def test_unknown_pipeline_is_rejected_and_never_falls_back(client):
    response = upload(client, pipeline="stage9000")
    assert response.status_code == 422
    assert response.get_json()["error"]["code"] == "unknown_pipeline"


def test_unreadable_image_is_a_client_error(client):
    response = upload(client, b"this is not an image")
    assert response.status_code == 400
    assert response.get_json()["error"]["code"] == "image_unreadable"


def test_unsupported_media_type_is_rejected_before_decoding(client):
    response = upload(client, png_bytes(fmt="GIF"), filename="a.gif", content_type="image/gif")
    assert response.status_code == 415
    assert response.get_json()["error"]["code"] == "unsupported_type"


def test_image_just_over_the_image_limit_is_rejected(client):
    response = upload(client, b"0" * (config.MAX_IMAGE_BYTES + 1))
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "image_too_large"


def test_request_over_the_request_limit_is_rejected(client):
    response = upload(client, b"0" * (config.MAX_REQUEST_BYTES + 1))
    assert response.status_code == 413
    assert response.get_json()["error"]["code"] == "image_too_large"


def test_get_on_predict_is_not_allowed(client):
    response = client.get(ENDPOINT)
    assert response.status_code == 405
    assert response.get_json()["error"]["code"] == "method_not_allowed"


def test_unavailable_pipeline_returns_503():
    registry = build_registry()
    registry.peek(config.AUGMENTED_CNN).state.warmed = None      # simulate a failed warm-up
    client = create_app(registry=registry, prepare=False).test_client()
    response = upload(client, pipeline=config.AUGMENTED_CNN)
    assert response.status_code == 503
    assert response.get_json()["error"]["code"] == "pipeline_unavailable"


# ------------------------------------- unexpected errors are 500, never 400

def test_unexpected_preprocessing_error_is_500_not_a_bad_image(client, monkeypatch):
    def boom(_data):
        raise KeyError("a programming error, not a bad image")
    monkeypatch.setattr("api.app.prepare_image", boom)
    response = upload(client)
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "internal_error"


@pytest.mark.parametrize("exception", [KeyError("k"), AttributeError("a"), MemoryError()])
def test_other_unexpected_preprocessing_errors_are_also_500(client, monkeypatch, exception):
    def boom(_data):
        raise exception
    monkeypatch.setattr("api.app.prepare_image", boom)
    assert upload(client).status_code == 500


def test_unexpected_inference_error_is_500(client, registry):
    def boom(_batch):
        raise RuntimeError("inference blew up")
    monkeypatch_target = registry.peek(config.SPECIALIST6)
    monkeypatch_target.classify = boom
    response = upload(client)
    assert response.status_code == 500
    assert response.get_json()["error"]["code"] == "internal_error"


def test_error_responses_leak_no_traceback_path_or_exception_text(client, monkeypatch):
    def boom(_data):
        raise KeyError("/Users/secret/path/to/weights.keras")
    monkeypatch.setattr("api.app.prepare_image", boom)
    raw = upload(client).get_data(as_text=True)
    assert "Traceback" not in raw
    assert "/Users/" not in raw
    assert "weights.keras" not in raw
    assert "KeyError" not in raw


@pytest.mark.parametrize("make_request", [
    lambda c: upload(c, b"not an image"),
    lambda c: upload(c, filename=""),
    lambda c: upload(c, pipeline="nope"),
    lambda c: upload(c, png_bytes(fmt="GIF"), filename="a.gif", content_type="image/gif"),
])
def test_every_error_body_has_the_standard_shape(client, make_request):
    body = make_request(client).get_json()
    assert set(body) == {"request_id", "error"}
    assert set(body["error"]) == {"code", "message"}
    assert body["error"]["code"] in {
        "image_missing", "image_unreadable", "unsupported_type",
        "image_too_large", "image_dimensions_too_large", "unknown_pipeline", "pipeline_unavailable",
        "method_not_allowed", "internal_error"}


def test_request_ids_are_unique_per_request(client):
    first = upload(client).get_json()["request_id"]
    second = upload(client).get_json()["request_id"]
    assert first and second and first != second


# -------------------------------------------------------------- /api/models

def test_models_endpoint_loads_nothing_and_runs_no_inference(registry):
    class WouldLoad(Specialist6Pipeline):
        def load(self):
            raise AssertionError("/api/models must never load a model")

    pipeline = make_ready(WouldLoad.for_testing(
        gate=StubModel([[0.97]]), model=StubModel([SPECIES_PROBS]),
        class_names=SPECIALIST6_CLASSES, gate_threshold=GATE_T,
        p_other_threshold=P_OTHER_T))
    registry = Registry([pipeline])
    client = create_app(registry=registry, prepare=False).test_client()

    before = (pipeline.gate.calls, pipeline.model.calls)
    body = client.get("/api/models").get_json()
    assert (pipeline.gate.calls, pipeline.model.calls) == before
    assert body["default_pipeline"] == config.SPECIALIST6
    assert [p["id"] for p in body["pipelines"]] == [config.SPECIALIST6]


def test_models_endpoint_lists_all_three_with_their_metadata(client):
    body = client.get("/api/models").get_json()
    ids = [p["id"] for p in body["pipelines"]]
    assert ids == list(config.PIPELINE_ORDER)
    by_id = {p["id"]: p for p in body["pipelines"]}
    assert by_id[config.AUGMENTED_CNN]["rejection_capable"] is False
    assert by_id[config.AUGMENTED_CNN]["pre_selection_caution"]
    assert by_id[config.SPECIALIST6]["pre_selection_caution"] is None
    for descriptor in body["pipelines"]:
        assert "Stage" not in descriptor["display_name"]
        assert descriptor["state"]["warmed"] is not None


def test_models_endpoint_does_not_unload_anything(client):
    first = client.get("/api/models").get_json()
    assert upload(client).status_code == 200
    second = client.get("/api/models").get_json()
    assert first["pipelines"][0]["state"] == second["pipelines"][0]["state"]


def test_models_endpoint_exposes_no_secret_or_absolute_path(client):
    raw = client.get("/api/models").get_data(as_text=True)
    assert "/Users/" not in raw
    assert ".keras" not in raw          # descriptors carry no checkpoint paths


# -------------------------------------------------------------- /api/health

def test_health_reports_warm_up_shapes_per_pipeline(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"
    assert body["tensorflow"]
    assert body["pipelines"][config.SPECIALIST6]["warmed"] == {
        "gate": [1, 1], "specialist6": [1, 6]}
    assert body["pipelines"][config.STAGE3_MOBILENET]["warmed"] == {
        "gate": [1, 1], "embedder_embedding": [1, 1280], "embedder_probabilities": [1, 5]}
    assert body["pipelines"][config.AUGMENTED_CNN]["warmed"] == {"model": [1, 5]}


class _CnnThatFailsToLoad(AugmentedCnnPipeline):
    def verify(self):
        pass

    def load(self):
        raise OSError("Unable to open /Users/someone/private/flower_model_v2.keras")


def _registry_with_failed_cnn():
    ready = build_registry()
    failed = _CnnThatFailsToLoad()
    failed.prepare()
    return Registry([ready.peek(config.SPECIALIST6), ready.peek(config.STAGE3_MOBILENET), failed])


def test_health_reports_degraded_when_a_pipeline_failed():
    client = create_app(registry=_registry_with_failed_cnn(), prepare=False).test_client()
    body = client.get("/api/health").get_json()
    assert body["status"] == "degraded"
    assert body["pipelines"][config.AUGMENTED_CNN]["load_error"] == "Model loading failed."


@pytest.mark.parametrize("endpoint", ["/api/health", "/api/models"])
def test_a_failed_load_exposes_no_exception_text_or_path(endpoint):
    client = create_app(registry=_registry_with_failed_cnn(), prepare=False).test_client()
    raw = client.get(endpoint).get_data(as_text=True)
    for leaked in ("/Users/", "flower_model_v2.keras", "OSError", "Unable to open", "Traceback"):
        assert leaked not in raw


def test_health_leaks_no_absolute_path(client):
    assert "/Users/" not in client.get("/api/health").get_data(as_text=True)


# ------------------------------------------------------------------- config

def test_request_size_limit_is_configured(registry):
    app = create_app(registry=registry, prepare=False)
    assert app.config["MAX_CONTENT_LENGTH"] == config.MAX_REQUEST_BYTES


def test_no_route_serves_a_model_file(registry):
    app = create_app(registry=registry, prepare=False)
    rules = {str(rule) for rule in app.url_map.iter_rules()}
    assert rules == {"/api/predict", "/api/models", "/api/health"}
    assert app.static_folder is None
    client = app.test_client()
    for path in ("/static/flower_gate.keras",
                 "/static/../flower_gate.keras",
                 "/flower_model_v2.keras"):
        assert client.get(path).status_code in (404, 308)


def test_response_never_contains_raw_model_bytes(client):
    raw = upload(client).get_data()
    assert b"\x50\x4b\x03\x04" not in raw          # no zip header: .keras files are zips
    assert json.loads(raw)["provenance"]["model_sha256"]


# ---------------------------------------------- oversized pixel dimensions

def _fail_if_decoded(_data):
    raise AssertionError("an oversized image must be rejected before decoding")


@pytest.mark.parametrize("size", [
    (8000, 5001),      # just over the 40-megapixel limit (Pillow only warns here)
    (9000, 9000),      # over twice the limit: Pillow raises DecompressionBombError
])
def test_oversized_dimensions_are_rejected_before_decoding(client, monkeypatch, size):
    monkeypatch.setattr("api.app.prepare_image", _fail_if_decoded)
    data = png_bytes(size=size)
    assert len(data) < config.MAX_IMAGE_BYTES        # small file, huge image
    response = upload(client, data)
    assert response.status_code == 413
    body = response.get_json()
    assert body["error"]["code"] == "image_dimensions_too_large"
    assert set(body) == {"request_id", "error"}


def test_image_exactly_at_the_pixel_limit_is_decoded(client, monkeypatch):
    calls = []

    def fake_prepare(data):
        calls.append(len(data))
        return np.zeros((1, 128, 128, 3), np.float32)

    monkeypatch.setattr("api.app.prepare_image", fake_prepare)
    assert 8000 * 5000 == config.MAX_IMAGE_PIXELS
    response = upload(client, png_bytes(size=(8000, 5000)))
    assert response.status_code == 200
    assert calls


def test_check_image_dimensions_leaves_unreadable_files_to_the_decoder():
    from api.preprocess import check_image_dimensions
    assert check_image_dimensions(b"not an image") is None
    assert check_image_dimensions(png_bytes()) is None


def test_check_image_dimensions_raises_for_an_oversized_header():
    from api.errors import ImageTooLarge
    from api.preprocess import check_image_dimensions
    with pytest.raises(ImageTooLarge):
        check_image_dimensions(png_bytes(size=(8000, 5001)))


def test_response_keeps_the_documented_key_order(client):
    raw = upload(client).get_data(as_text=True)
    keys = list(json.loads(raw))
    assert keys[:2] == ["request_id", "pipeline"]
    assert keys[-1] == "timing_ms"
