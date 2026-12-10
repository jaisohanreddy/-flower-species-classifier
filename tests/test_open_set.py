"""Tests for open_set.py (Stage 3: non-flower / unknown flower / supported species)
and the --open-set mode of predict.py.

Stand-in models are built in memory: the "specialist" averages the image
colour (its embedding) and picks the nearest of five prototype colours; the
"gate" accepts any image that is not nearly black. No dataset is needed. The
last test uses the real trained models and is skipped when they are absent.
"""
import io
import json
import math

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import open_set as osr
import predict
from predict import IMG_SIZE, prepare_image

CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]   # = classes.json
PROTOS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1]], dtype=np.float32)
GATE_T, ENTROPY_T = 0.5, 0.5


def specialist_model():
    """Embedding = mean RGB in [0, 1]; logits favour the nearest prototype."""
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1 / 255)(inp)
    emb = tf.keras.layers.GlobalAveragePooling2D()(x)
    dense = tf.keras.layers.Dense(5, activation="softmax")
    out = dense(emb)
    model = tf.keras.Model(inp, out)
    # logit_c = 20 * (2 e.p_c - |p_c|^2) = -20 |e - p_c|^2 + (term shared by all classes)
    dense.set_weights([40 * PROTOS.T, -20 * (PROTOS ** 2).sum(axis=1)])
    return model


def gate_model():
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.GlobalAveragePooling2D()(tf.keras.layers.Rescaling(1 / 255)(inp))
    dense = tf.keras.layers.Dense(1, activation="sigmoid")
    out = dense(x)
    model = tf.keras.Model(inp, out)
    dense.set_weights([np.full((3, 1), 10.0, dtype=np.float32), np.array([-3.0], dtype=np.float32)])
    return model


def rejector():
    rng = np.random.default_rng(0)
    labels = np.repeat(np.arange(5), 20)
    emb = PROTOS[labels] + rng.normal(0, 0.03, (100, 3))
    return osr.Rejector.fit(emb, labels)


def system(method="entropy", threshold=ENTROPY_T):
    return osr.FlowerSystem(gate_model(), GATE_T, specialist_model(), CLASSES,
                            rejector(), method, threshold)


def image_bytes(colour, fmt="PNG"):
    buf = io.BytesIO()
    Image.new("RGB", (60, 40), colour).save(buf, format=fmt)
    return buf.getvalue()


def batch(colour):
    return prepare_image(image_bytes(colour))


# ------------------------------------------------------------ the three outcomes

def test_supported_flower_gets_its_species():
    r = system().classify(batch((255, 0, 0)))[0]
    assert r["decision"] == osr.SUPPORTED and r["species"] == "daisy"
    assert r["class_scores"][0][0] == "daisy"
    assert r["unknown_score"] <= ENTROPY_T


def test_each_prototype_maps_to_its_class():
    s = system()
    for c, proto in enumerate(PROTOS):
        r = s.classify(batch(tuple(int(v) for v in proto * 255)))[0]
        assert (r["decision"], r["species"]) == (osr.SUPPORTED, CLASSES[c])


def test_ambiguous_flower_is_rejected_as_unknown():
    r = system().classify(batch((128, 128, 128)))[0]   # equally far from all prototypes
    assert r["decision"] == osr.UNKNOWN_FLOWER and r["species"] is None
    assert r["unknown_score"] > ENTROPY_T


def test_non_flower_is_rejected_by_the_gate_first():
    r = system().classify(batch((0, 0, 0)))[0]
    assert r["decision"] == osr.NON_FLOWER
    assert r["species"] is None and r["unknown_score"] is None
    assert r["gate_score"] < GATE_T


@pytest.mark.parametrize("method", ["mahalanobis", "knn"])
def test_embedding_methods_separate_known_and_unknown(method):
    s = system(method, threshold=0.0)
    known = osr.unknown_scores(None, PROTOS, s.rejector, (method,))[method]
    far = osr.unknown_scores(None, np.array([[0.5, 0.5, 0.5]]), s.rejector, (method,))[method]
    assert far[0] > known.max()


# ----------------------------------------------------------- threshold behaviour

def test_gate_score_equal_to_threshold_is_accepted():
    p = np.eye(5)[0]
    assert osr.decide(GATE_T, GATE_T, p, 0.0, 1.0, CLASSES)["decision"] == osr.SUPPORTED
    assert osr.decide(np.nextafter(GATE_T, 0), GATE_T, p, 0.0, 1.0, CLASSES)["decision"] == osr.NON_FLOWER


def test_unknown_score_equal_to_threshold_is_accepted():
    p = np.eye(5)[2]
    assert osr.decide(0.9, GATE_T, p, 0.3, 0.3, CLASSES)["species"] == "rose"
    assert osr.decide(0.9, GATE_T, p, np.nextafter(0.3, 1), 0.3, CLASSES)["decision"] == osr.UNKNOWN_FLOWER


def test_threshold_for_frr_rejects_the_requested_fraction():
    scores = np.arange(1000, dtype=float)
    t = osr.threshold_for_frr(scores, 0.05)
    assert osr.is_unknown(scores, t).mean() == pytest.approx(0.05, abs=0.002)


def test_raising_the_threshold_turns_unknown_into_supported():
    grey = batch((128, 128, 128))
    assert system(threshold=ENTROPY_T).classify(grey)[0]["decision"] == osr.UNKNOWN_FLOWER
    assert system(threshold=math.log(5) + 1).classify(grey)[0]["decision"] == osr.SUPPORTED


def test_confidence_scores_known_values():
    s = osr.confidence_scores(np.array([[0.2] * 5, [1, 0, 0, 0, 0]]))
    np.testing.assert_allclose(s["msp"], [0.8, 0.0], atol=1e-9)
    np.testing.assert_allclose(s["margin"], [1.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(s["entropy"], [math.log(5), 0.0], atol=1e-9)


# -------------------------------------------------------- loading and inference

def write_system(tmp_path, class_names=CLASSES, method="entropy"):
    paths = {"gate_path": tmp_path / "gate.keras", "gate_threshold_path": tmp_path / "gate_threshold.json",
             "specialist_path": tmp_path / "spec.keras", "params_path": tmp_path / "rej.npz",
             "config_path": tmp_path / "config.json"}
    gate_model().save(paths["gate_path"])
    specialist_model().save(paths["specialist_path"])
    paths["gate_threshold_path"].write_text(json.dumps({"threshold": GATE_T}))
    rejector().save(paths["params_path"])
    paths["config_path"].write_text(json.dumps({"selected_method": method, "class_names": class_names,
                                                "thresholds": {"entropy": ENTROPY_T, "msp": 0.4}}))
    return paths


def test_saved_system_loads_and_gives_same_decisions(tmp_path):
    loaded = osr.load_system(**write_system(tmp_path))
    assert loaded.method == "entropy" and loaded.unknown_threshold == ENTROPY_T
    for colour in [(255, 0, 0), (128, 128, 128), (0, 0, 0)]:
        a = loaded.classify(batch(colour))[0]
        b = system().classify(batch(colour))[0]
        assert a["decision"] == b["decision"] and a["species"] == b["species"]
        assert a["gate_score"] == pytest.approx(b["gate_score"], abs=1e-5)


def test_rejector_save_load_round_trip(tmp_path):
    r = rejector()
    r.save(tmp_path / "r.npz")
    q = osr.Rejector.load(tmp_path / "r.npz")
    x = np.array([[0.5, 0.5, 0.5], [1, 0, 0]])
    np.testing.assert_allclose(r.mahalanobis(x), q.mahalanobis(x))
    np.testing.assert_allclose(r.knn(x), q.knn(x))


def test_method_override_and_missing_threshold(tmp_path):
    paths = write_system(tmp_path)
    assert osr.load_system(**paths, method="msp").unknown_threshold == 0.4
    with pytest.raises(osr.OpenSetLoadError, match="no calibrated threshold"):
        osr.load_system(**paths, method="knn")


@pytest.mark.parametrize("missing", ["gate_path", "gate_threshold_path", "config_path", "specialist_path"])
def test_missing_file_is_a_clear_error(tmp_path, missing):
    paths = write_system(tmp_path)
    paths[missing].unlink()
    with pytest.raises(osr.OpenSetLoadError, match="not found"):
        osr.load_system(**paths)


def test_confidence_method_does_not_need_rejector_params(tmp_path):
    paths = write_system(tmp_path)
    paths["params_path"].unlink()
    loaded = osr.load_system(**paths)          # selected method: entropy
    assert loaded.rejector is None
    assert loaded.classify(batch((128, 128, 128)))[0]["decision"] == osr.UNKNOWN_FLOWER


def test_embedding_method_needs_rejector_params(tmp_path):
    paths = write_system(tmp_path)
    config = json.loads(paths["config_path"].read_text())
    config["thresholds"]["knn"] = 0.5
    paths["config_path"].write_text(json.dumps(config))
    assert osr.load_system(**paths, method="knn").rejector is not None
    paths["params_path"].unlink()
    with pytest.raises(osr.OpenSetLoadError, match="needed for the knn method"):
        osr.load_system(**paths, method="knn")


def test_config_for_other_classes_is_refused(tmp_path):
    with pytest.raises(osr.OpenSetLoadError, match="different classes"):
        osr.load_system(**write_system(tmp_path, class_names=CLASSES[::-1]))


def test_specialist_without_pooling_layer_is_refused():
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    out = tf.keras.layers.Dense(5, activation="softmax")(tf.keras.layers.Flatten()(inp))
    with pytest.raises(osr.OpenSetLoadError, match="GlobalAveragePooling2D"):
        osr.embedding_model(tf.keras.Model(inp, out))


def test_rejector_needs_every_class():
    with pytest.raises(ValueError):
        osr.Rejector.fit(np.zeros((20, 3)), np.r_[np.zeros(10), np.full(10, 2)])


# ------------------------------------------------------------ predict.py --open-set

def run_cli(monkeypatch, capsys, args):
    monkeypatch.setattr("sys.argv", ["predict.py", *args])
    predict.main()
    return capsys.readouterr().out


@pytest.mark.parametrize("colour, expected", [((255, 0, 0), "supported flower: daisy"),
                                              ((128, 128, 128), "unknown flower"),
                                              ((0, 0, 0), "not a flower")])
def test_cli_open_set_mode(tmp_path, monkeypatch, capsys, colour, expected):
    img = tmp_path / "x.png"
    img.write_bytes(image_bytes(colour))
    monkeypatch.setattr(osr, "load_system", lambda: system())
    out = run_cli(monkeypatch, capsys, [str(img), "--open-set"])
    assert f"Decision: {expected}" in out


def test_cli_open_set_unreadable_image_exits_before_loading(tmp_path, monkeypatch):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    monkeypatch.setattr(osr, "load_system", lambda: pytest.fail("models must not be loaded"))
    monkeypatch.setattr("sys.argv", ["predict.py", str(bad), "--open-set"])
    with pytest.raises(SystemExit, match="not a readable image"):
        predict.main()


def test_cli_open_set_missing_components_exit_with_message(tmp_path, monkeypatch):
    img = tmp_path / "x.png"
    img.write_bytes(image_bytes((255, 0, 0)))

    def fail():
        raise osr.OpenSetLoadError("Required file not found: open_set_config.json")
    monkeypatch.setattr(osr, "load_system", fail)
    monkeypatch.setattr("sys.argv", ["predict.py", str(img), "--open-set"])
    with pytest.raises(SystemExit, match="open_set_config.json"):
        predict.main()


# -------------------------------------------------------------- real models

REAL = [osr.GATE_MODEL, osr.GATE_THRESHOLD, osr.SPECIALIST_MODEL, osr.REJECTOR_CONFIG]


@pytest.mark.skipif(not all(p.is_file() for p in REAL), reason="trained models or calibration not present")
def test_real_system_loads_and_runs():
    s = osr.load_system()
    config = json.loads(osr.REJECTOR_CONFIG.read_text())
    assert s.method == config["selected_method"]
    assert s.unknown_threshold == config["thresholds"][s.method]
    assert s.gate_threshold == json.loads(osr.GATE_THRESHOLD.read_text())["threshold"]
    rng = np.random.default_rng(3)
    img = Image.fromarray(rng.integers(0, 256, (90, 120, 3), dtype=np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    r = s.classify(prepare_image(buf.getvalue()))[0]
    assert r["decision"] in (osr.NON_FLOWER, osr.UNKNOWN_FLOWER, osr.SUPPORTED)
    assert sum(score for _, score in r["class_scores"]) == pytest.approx(1.0, abs=1e-4)
