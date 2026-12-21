"""End-to-end checks against the real checkpoints.

Skipped when the weights are absent. These are the only tests here that load
real models; everything else uses stand-ins.
"""
import io

import numpy as np
import pytest
from PIL import Image

import open_set as osr
from api import config
from api.app import create_app
from api.pipelines import build_registry
from api.preprocess import prepare_image

REQUIRED = [
    config.SPECIALIST6_MODEL,
    config.GATE_MODEL,
    config.FINETUNED_MODEL,
    config.AUGMENTED_CNN_MODEL,
    config.GATE_THRESHOLD_JSON,
    config.STAGE3_CONFIG_JSON,
    config.SPECIALIST6_CALIBRATION_JSON,
]

pytestmark = pytest.mark.skipif(
    not all(path.is_file() for path in REQUIRED),
    reason="trained checkpoints or frozen calibration not present",
)


def photo_bytes(seed=3, size=(120, 90)):
    rng = np.random.default_rng(seed)
    array = rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="JPEG")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def prepared_registry():
    registry = build_registry()
    results = registry.prepare_all()
    assert all(results.values()), registry.health()
    return registry


def test_all_three_pipelines_verify_load_and_warm(prepared_registry):
    # health() reports the JSON-serialisable form, so shapes come back as lists.
    health = prepared_registry.health()
    assert health[config.SPECIALIST6]["warmed"] == {"gate": [1, 1], "specialist6": [1, 6]}
    assert health[config.STAGE3_MOBILENET]["warmed"] == {
        "gate": [1, 1], "embedder_embedding": [1, 1280], "embedder_probabilities": [1, 5]}
    assert health[config.AUGMENTED_CNN]["warmed"] == {"model": [1, 5]}
    for state in health.values():
        assert state["integrity_verified"] and state["loaded"]
        assert state["load_error"] is None


def test_specialist6_derives_its_indices_from_the_real_checkpoint(prepared_registry):
    pipeline = prepared_registry.get(config.SPECIALIST6)
    assert pipeline.class_names == config.EXPECTED_SPECIALIST6_CLASSES
    assert pipeline.other_index == 5
    assert [int(i) for i in pipeline.known_index] == [0, 1, 2, 3, 4]
    assert pipeline.p_other_threshold == config.SPECIALIST6_P_OTHER_THRESHOLD
    assert pipeline.gate_threshold == config.GATE_THRESHOLD


def test_specialist6_returns_a_valid_decision(prepared_registry):
    batch = prepare_image(photo_bytes())
    result = prepared_registry.get(config.SPECIALIST6).classify(batch)
    assert result["outcome"] in (config.OUTCOME_SPECIES, config.OUTCOME_UNKNOWN_FLOWER,
                                 config.OUTCOME_NON_FLOWER)
    if result["outcome"] == config.OUTCOME_NON_FLOWER:
        assert result["class_scores"] == []
    else:
        assert len(result["class_scores"]) == 6
        assert sum(s["score"] for s in result["class_scores"]) == pytest.approx(1.0, abs=1e-4)


def test_stage3_through_the_api_matches_open_set_called_directly(prepared_registry):
    batch = prepare_image(photo_bytes(seed=7))
    api_result = prepared_registry.get(config.STAGE3_MOBILENET).classify(batch)

    direct = osr.load_system().classify(batch)[0]
    expected = {osr.NON_FLOWER: config.OUTCOME_NON_FLOWER,
                osr.UNKNOWN_FLOWER: config.OUTCOME_UNKNOWN_FLOWER,
                osr.SUPPORTED: config.OUTCOME_SPECIES}[direct["decision"]]

    assert api_result["outcome"] == expected
    assert api_result["species"] == direct["species"]
    assert api_result["decision_path"][0]["score"] == pytest.approx(
        direct["gate_score"], abs=1e-5)


def test_augmented_cnn_names_a_species_for_any_image(prepared_registry):
    batch = prepare_image(photo_bytes(seed=11))
    result = prepared_registry.get(config.AUGMENTED_CNN).classify(batch)
    assert result["outcome"] == config.OUTCOME_SPECIES
    assert result["species"] in config.EXPECTED_KNOWN5_CLASSES
    assert result["rejection_capable"] is False


def test_the_real_app_serves_all_three_pipelines(prepared_registry):
    app = create_app(registry=prepared_registry, prepare=False)
    client = app.test_client()
    for pipeline_id in config.PIPELINE_ORDER:
        response = client.post(
            "/api/predict", content_type="multipart/form-data",
            data={"image": (io.BytesIO(photo_bytes(seed=5)), "a.jpg", "image/jpeg"),
                  "pipeline": pipeline_id})
        assert response.status_code == 200, response.get_json()
        assert response.get_json()["pipeline"] == pipeline_id


def test_frozen_artefacts_are_unchanged_after_serving(prepared_registry):
    """Serving must never write to a research artefact."""
    from api import integrity
    assert integrity.sha256(config.SPECIALIST6_MODEL) == config.SPECIALIST6_SHA256
    assert integrity.sha256(config.GATE_MODEL) == config.GATE_SHA256
    assert integrity.sha256(config.FINETUNED_MODEL) == config.FINETUNED_SHA256
    assert integrity.sha256(config.AUGMENTED_CNN_MODEL) == config.AUGMENTED_CNN_SHA256
    assert integrity.sha256(config.GATE_THRESHOLD_JSON) == config.GATE_THRESHOLD_SHA256
    assert integrity.sha256(config.STAGE3_CONFIG_JSON) == config.STAGE3_CONFIG_SHA256
    assert (integrity.sha256(config.SPECIALIST6_CALIBRATION_JSON)
            == config.SPECIALIST6_CALIBRATION_SHA256)
