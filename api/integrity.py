"""Read-only verification of the frozen artefacts the API serves.

Every function here opens files for reading only. Nothing in this module
writes, moves or deletes anything, and no value from a frozen file is ever
corrected: a mismatch raises IntegrityError and the caller refuses to serve.
"""
import hashlib
import json
from pathlib import Path

from api import config
from api.errors import IntegrityError, MissingArtefact

_CHUNK = 1024 * 1024


def is_training_output(path):
    """True for a trained checkpoint or a file training saved beside one.

    Those are not distributed with the repository. Everything else the API
    reads (thresholds, calibration, the root class list) is committed to it.
    """
    path = Path(path).resolve()
    return path.suffix == ".keras" or path.parent == config.SPECIALIST6_MODEL.parent.resolve()


def sha256(path):
    """SHA-256 of a file, read in chunks so large checkpoints stay cheap."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def require_file(path, label):
    path = Path(path)
    if not path.is_file():
        if is_training_output(path):
            reason = ("Trained model files, and the files saved beside them, are not "
                      "distributed with this repository; see the README section "
                      "'What cloning gives you'.")
        else:
            reason = ("This file is committed to the repository, so the checkout is "
                      "incomplete or the file was moved or deleted; restore it from the "
                      "repository.")
        raise MissingArtefact(f"{label}: file not found ({path.name}). {reason}")
    return path


def verify_file(path, expected_sha256, label):
    """Check a file's SHA-256 against the audited value. Returns the digest."""
    path = require_file(path, label)
    actual = sha256(path)
    if actual != expected_sha256:
        if is_training_output(path):
            reason = ("This is not the checkpoint this service was calibrated against, so "
                      "its frozen thresholds do not describe it.")
        else:
            reason = "This committed file differs from its audited version."
        raise IntegrityError(
            f"{label}: {path.name} has SHA-256 {actual}, expected {expected_sha256}. "
            f"{reason} Refusing to serve it."
        )
    return actual


def read_threshold(json_path, keys, expected, label):
    """Read a threshold out of a frozen JSON file and check it equals `expected`.

    `keys` is the path of mapping keys to walk, e.g. ("thresholds", "entropy").
    The value is always taken from the file; `expected` only guards against the
    file having changed since the audit.
    """
    data = read_json(json_path)
    node = data
    for key in keys:
        if not isinstance(node, dict) or key not in node:
            raise IntegrityError(
                f"{label}: {Path(json_path).name} has no entry {'.'.join(keys)}"
            )
        node = node[key]
    if not isinstance(node, (int, float)):
        raise IntegrityError(f"{label}: {'.'.join(keys)} is not a number")
    value = float(node)
    if value != expected:
        raise IntegrityError(
            f"{label}: threshold {'.'.join(keys)} is {value!r}, expected {expected!r}. "
            "A frozen calibration changed; refusing to serve it."
        )
    return value


def verify_class_list(json_path, expected, label):
    """Check a classes.json matches an expected list exactly, order included."""
    names = read_json(require_file(json_path, label))
    if names != expected:
        raise IntegrityError(
            f"{label}: {Path(json_path).name} lists {names}, expected {expected} "
            "(order matters, because class indices are derived from it)."
        )
    return list(names)


def verify_output_width(model, expected, label):
    width = model.output_shape[-1]
    if width != expected:
        raise IntegrityError(f"{label}: model has {width} outputs, expected {expected}")
    return width


def verify_output_shape(model, expected, label):
    shape = tuple(model.output_shape[1:])
    if shape != tuple(expected):
        raise IntegrityError(f"{label}: model output shape is {shape}, expected {tuple(expected)}")
    return shape
