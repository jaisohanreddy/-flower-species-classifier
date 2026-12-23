"""Integrity guards for the inference API.

These tests double as a tripwire on the frozen research artefacts: if a
checkpoint, threshold or class list changes, they fail loudly here rather than
silently changing what the website serves. No model is loaded.
"""
import json

import pytest

from api import config, integrity
from api.errors import IntegrityError, MissingArtefact

# ------------------------------------------------- audited hashes vs the files

CHECKPOINTS = [
    ("specialist6 seed 42", config.SPECIALIST6_MODEL, config.SPECIALIST6_SHA256),
    ("flower gate", config.GATE_MODEL, config.GATE_SHA256),
    ("mobilenet finetuned", config.FINETUNED_MODEL, config.FINETUNED_SHA256),
    ("augmented cnn", config.AUGMENTED_CNN_MODEL, config.AUGMENTED_CNN_SHA256),
]

CONFIG_FILES = [
    ("gate_threshold.json", config.GATE_THRESHOLD_JSON, config.GATE_THRESHOLD_SHA256),
    ("open_set_config.json", config.STAGE3_CONFIG_JSON, config.STAGE3_CONFIG_SHA256),
    ("calibration_specialist6_r2.json", config.SPECIALIST6_CALIBRATION_JSON,
     config.SPECIALIST6_CALIBRATION_SHA256),
]


@pytest.mark.parametrize("label, path, expected", CHECKPOINTS + CONFIG_FILES,
                         ids=[c[0] for c in CHECKPOINTS + CONFIG_FILES])
def test_audited_hash_matches_the_file_on_disk(label, path, expected):
    if not path.is_file():
        pytest.skip(f"{label} not present")
    assert integrity.verify_file(path, expected, label) == expected


# ------------------------------------- audited hashes vs their in-repo authority

def test_specialist6_hash_matches_its_calibration_file():
    recorded = integrity.read_json(config.SPECIALIST6_CALIBRATION_JSON)
    seed = recorded["seeds"][str(config.SPECIALIST6_SEED)]
    assert seed["model_sha256"] == config.SPECIALIST6_SHA256


def test_stage3_hashes_match_the_open_set_config():
    inputs = integrity.read_json(config.STAGE3_CONFIG_JSON)["inputs_sha256"]
    assert inputs["flower_gate.keras"] == config.GATE_SHA256
    assert inputs["flower_mobilenet_finetuned.keras"] == config.FINETUNED_SHA256
    assert inputs["gate_threshold.json"] == config.GATE_THRESHOLD_SHA256


def test_augmented_cnn_hash_matches_the_frozen_cnn_evaluation():
    recorded = integrity.read_json(config.BASE_DIR / "results" / "evaluation_cnn.json")
    assert (recorded["models"]["flower_model_v2.keras"]["model_sha256"]
            == config.AUGMENTED_CNN_SHA256)


def test_calibration_hash_matches_the_stage4_evaluation_script():
    source = (config.BASE_DIR / "open_set_data" / "stage4"
              / "evaluate_stage4_r2.py").read_text(encoding="utf-8")
    assert config.SPECIALIST6_CALIBRATION_SHA256 in source


def test_open_set_config_is_pinned_here_because_the_repo_pins_it_nowhere():
    """It is the authority for four other hashes but has none of its own."""
    assert integrity.verify_file(
        config.STAGE3_CONFIG_JSON, config.STAGE3_CONFIG_SHA256, "root of trust"
    ) == "5a3c0ef750552b87373fcb2ae42ac584cdcff6072eafb07b84efcd0b4a825e0c"


# -------------------------------------------- thresholds read from frozen files

def test_thresholds_read_from_the_frozen_files_match_the_audited_literals():
    assert integrity.read_threshold(
        config.GATE_THRESHOLD_JSON, ("threshold",),
        config.GATE_THRESHOLD, "gate") == config.GATE_THRESHOLD
    assert integrity.read_threshold(
        config.STAGE3_CONFIG_JSON, ("thresholds", "entropy"),
        config.STAGE3_ENTROPY_THRESHOLD, "entropy") == config.STAGE3_ENTROPY_THRESHOLD
    assert integrity.read_threshold(
        config.SPECIALIST6_CALIBRATION_JSON,
        ("seeds", str(config.SPECIALIST6_SEED), "threshold"),
        config.SPECIALIST6_P_OTHER_THRESHOLD, "p_other") == config.SPECIALIST6_P_OTHER_THRESHOLD


def test_stage3_still_selects_entropy():
    assert integrity.read_json(config.STAGE3_CONFIG_JSON)["selected_method"] == "entropy"


# ------------------------------------------------------------------ class lists

def test_class_lists_and_their_order():
    # The root list is committed, so it is always checked.
    assert integrity.verify_class_list(
        config.ROOT_CLASSES_JSON, config.EXPECTED_KNOWN5_CLASSES, "root") \
        == config.EXPECTED_KNOWN5_CLASSES
    # Specialist6's list is saved beside its checkpoint by training and is not
    # distributed, like the checkpoint itself.
    if not config.SPECIALIST6_CLASSES_JSON.is_file():
        pytest.skip("specialist6 classes.json not present")
    assert integrity.verify_class_list(
        config.SPECIALIST6_CLASSES_JSON, config.EXPECTED_SPECIALIST6_CLASSES,
        "specialist6") == ["daisy", "dandelion", "rose", "sunflower", "tulip", "other"]


def test_every_specialist6_seed_folder_agrees_on_the_class_order():
    """Documents that the order is a property of the experiment, not of seed 42."""
    runs = config.BASE_DIR / "open_set_data" / "stage4" / "runs_r2" / "specialist6"
    folders = sorted(runs.glob("seed_*/classes.json")) if runs.is_dir() else []
    if not folders:
        pytest.skip("stage 4 runs not present")
    for path in folders:
        assert json.loads(path.read_text()) == config.EXPECTED_SPECIALIST6_CLASSES


# ------------------------------------------------------------- guards misfiring

def test_verify_file_rejects_a_changed_file(tmp_path):
    path = tmp_path / "x.json"
    path.write_bytes(b"original")
    digest = integrity.sha256(path)
    path.write_bytes(b"tampered")
    # A committed configuration file is not described as a checkpoint.
    with pytest.raises(IntegrityError, match="has SHA-256") as raised:
        integrity.verify_file(path, digest, "test artefact")
    assert "committed file differs from its audited version" in str(raised.value)
    assert "checkpoint" not in str(raised.value)


def test_require_file_reports_a_missing_file(tmp_path):
    # A missing checkpoint points at the undistributed weights...
    with pytest.raises(MissingArtefact, match="file not found") as raised:
        integrity.require_file(tmp_path / "absent.keras", "test artefact")
    assert "not distributed" in str(raised.value)
    # ...a missing committed file does not claim to be a trained model.
    with pytest.raises(MissingArtefact, match="file not found") as raised:
        integrity.require_file(tmp_path / "absent.json", "test artefact")
    assert "committed to the repository" in str(raised.value)
    assert "not distributed" not in str(raised.value)


def test_a_missing_file_is_distinguishable_from_a_changed_one(tmp_path):
    """So "you have not got the weights" never reads as "something was tampered with"."""
    with pytest.raises(MissingArtefact):
        integrity.verify_file(tmp_path / "absent.keras", "0" * 64, "test artefact")
    # Class lists are checked for presence too, not reported as a read error.
    with pytest.raises(MissingArtefact):
        integrity.verify_class_list(tmp_path / "classes.json", ["a"], "test artefact")
    # The files training saves beside the Specialist6 checkpoint are training outputs.
    assert integrity.is_training_output(config.SPECIALIST6_CLASSES_JSON)
    assert not integrity.is_training_output(config.ROOT_CLASSES_JSON)
    assert not integrity.is_training_output(config.SPECIALIST6_CALIBRATION_JSON)


def test_there_is_no_way_to_bypass_verification(tmp_path):
    """Strict integrity is the only supported behaviour: no flag, no escape hatch."""
    assert not hasattr(config, "ALLOW_UNVERIFIED_WEIGHTS")
    source = (config.BASE_DIR / "api").rglob("*.py")
    for module in source:
        text = module.read_text(encoding="utf-8")
        assert "ALLOW_UNVERIFIED" not in text, f"bypass referenced in {module.name}"
        assert "unaudited" not in text.lower(), f"bypass referenced in {module.name}"


def test_a_changed_checkpoint_says_why_its_thresholds_do_not_apply(tmp_path):
    """The message must not suggest reusing the frozen calibration."""
    path = tmp_path / "x.keras"
    path.write_bytes(b"retrained")
    with pytest.raises(IntegrityError, match="frozen thresholds do not describe it"):
        integrity.verify_file(path, "0" * 64, "test artefact")


def test_read_threshold_rejects_a_changed_value(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"thresholds": {"entropy": 0.5}}))
    assert integrity.read_threshold(path, ("thresholds", "entropy"), 0.5, "t") == 0.5
    with pytest.raises(IntegrityError, match="refusing to serve"):
        integrity.read_threshold(path, ("thresholds", "entropy"), 0.6, "t")


def test_read_threshold_reports_a_missing_key(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"thresholds": {}}))
    with pytest.raises(IntegrityError, match="no entry"):
        integrity.read_threshold(path, ("thresholds", "entropy"), 0.5, "t")


def test_verify_class_list_rejects_a_reordered_list(tmp_path):
    path = tmp_path / "classes.json"
    path.write_text(json.dumps(["other"] + config.EXPECTED_KNOWN5_CLASSES))
    with pytest.raises(IntegrityError, match="order matters"):
        integrity.verify_class_list(path, config.EXPECTED_SPECIALIST6_CLASSES, "test")


def test_sha256_matches_hashlib_for_a_small_file(tmp_path):
    import hashlib
    path = tmp_path / "x.bin"
    payload = b"a" * (3 * 1024 * 1024 + 7)      # spans several read chunks
    path.write_bytes(payload)
    assert integrity.sha256(path) == hashlib.sha256(payload).hexdigest()
