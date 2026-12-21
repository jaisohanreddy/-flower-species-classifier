"""Warm-up must execute every model a pipeline owns.

The defect these tests guard against: routing a synthetic image through
classify() lets the flower gate return non_flower, which short-circuits before
the downstream classifier runs and leaves its graph untraced. Warm-up
therefore invokes each model directly.
"""
import numpy as np
import pytest
from api_stubs import (
    FIVE_PROBS,
    GATE_T,
    KNOWN5_CLASSES,
    P_OTHER_T,
    SPECIALIST6_CLASSES,
    SPECIES_PROBS,
    StubModel,
    StubStage3System,
    stage3_decision,
)

import open_set as osr
from api.errors import IntegrityError
from api.pipelines import (
    AugmentedCnnPipeline,
    Specialist6Pipeline,
    Stage3MobileNetPipeline,
)
from api.pipelines import base as pipeline_base
from api.warmup import assert_shape, make_warm_batch


def test_warm_batch_has_the_model_input_shape_and_raw_pixel_range():
    batch = make_warm_batch()
    assert batch.shape == (1, 128, 128, 3)
    assert batch.dtype == np.float32
    assert 0.0 <= batch.min() and batch.max() <= 255.0


def test_specialist6_warm_up_runs_the_six_class_model_even_when_the_gate_rejects():
    """The exact defect being fixed: an always-rejecting gate must not skip it."""
    gate = StubModel([[0.0]])                       # would reject everything
    model = StubModel([SPECIES_PROBS])
    pipeline = Specialist6Pipeline.for_testing(
        gate=gate, model=model, class_names=SPECIALIST6_CLASSES,
        gate_threshold=GATE_T, p_other_threshold=P_OTHER_T)

    shapes = pipeline.warm_up()

    assert gate.calls == 1
    assert model.calls == 1, "the six-class model must be warmed independently of the gate"
    assert shapes == {"gate": (1, 1), "specialist6": (1, 6)}


def test_stage3_warm_up_runs_the_gate_and_the_embedder():
    """FlowerSystem.scores() calls `embedder`, not `specialist`."""
    system = StubStage3System(stage3_decision(osr.SUPPORTED))
    pipeline = Stage3MobileNetPipeline.for_testing(system)

    shapes = pipeline.warm_up()

    assert system.gate.calls == 1
    assert system.embedder.calls == 1
    assert system.classify_calls == 0, "warm-up must not go through classify()"
    assert shapes == {"gate": (1, 1), "embedder_embedding": (1, 1280),
                      "embedder_probabilities": (1, 5)}


def test_augmented_cnn_warm_up_runs_its_model():
    model = StubModel([FIVE_PROBS])
    pipeline = AugmentedCnnPipeline.for_testing(model, KNOWN5_CLASSES)
    assert pipeline.warm_up() == {"model": (1, 5)}
    assert model.calls == 1


@pytest.mark.parametrize("bad_output, expected_message", [
    ([[0.1, 0.2]], "expected (1, 1)"),
])
def test_warm_up_fails_when_a_model_returns_the_wrong_shape(bad_output, expected_message):
    pipeline = Specialist6Pipeline.for_testing(
        gate=StubModel(bad_output), model=StubModel([SPECIES_PROBS]),
        class_names=SPECIALIST6_CLASSES, gate_threshold=GATE_T, p_other_threshold=P_OTHER_T)
    with pytest.raises(IntegrityError, match=r"warm-up"):
        pipeline.warm_up()


def test_assert_shape_passes_and_fails_as_expected():
    assert assert_shape("m", (1, 6), (1, 6)) == (1, 6)
    with pytest.raises(IntegrityError, match="expected"):
        assert_shape("m", (1, 5), (1, 6))


def test_prepare_records_state_and_never_raises_on_failure():
    class Broken(AugmentedCnnPipeline):
        def verify(self):
            raise IntegrityError("checkpoint missing")

    pipeline = Broken()
    assert pipeline.prepare() is False
    assert pipeline.state.available is False
    assert pipeline.state.integrity_verified is False
    assert pipeline.state.load_error == pipeline_base.INTEGRITY_ERROR_MESSAGE
    assert "checkpoint missing" not in pipeline.state.load_error


SECRET_PATH = "/Users/someone/private/flower_mobilenet_finetuned.keras"


class _LoadFails(AugmentedCnnPipeline):
    def verify(self):
        pass

    def load(self):
        raise OSError(f"Unable to open file {SECRET_PATH}")


class _WarmUpFails(AugmentedCnnPipeline):
    def verify(self):
        pass

    def load(self):
        pass

    def warm_up(self):
        raise RuntimeError(f"graph failed reading {SECRET_PATH}")


@pytest.mark.parametrize("cls, expected", [
    (_LoadFails, pipeline_base.LOAD_ERROR_MESSAGES["load"]),
    (_WarmUpFails, pipeline_base.LOAD_ERROR_MESSAGES["warm_up"]),
])
def test_load_error_is_a_fixed_message_without_exception_text(cls, expected):
    pipeline = cls()
    assert pipeline.prepare() is False
    assert pipeline.state.load_error == expected
    for leaked in ("/Users/", ".keras", "OSError", "RuntimeError", "Unable to open"):
        assert leaked not in pipeline.state.load_error


def test_load_error_details_still_reach_the_server_log(caplog):
    with caplog.at_level("ERROR", logger="api.pipelines.base"):
        _LoadFails().prepare()
    assert "failed during load" in caplog.text
    assert SECRET_PATH in caplog.text            # the traceback is logged server-side


def test_state_reports_warm_up_shapes_for_health():
    model = StubModel([FIVE_PROBS])
    pipeline = AugmentedCnnPipeline.for_testing(model, KNOWN5_CLASSES)
    pipeline.state.warmed = pipeline.warm_up()
    assert pipeline.state.available is True
    assert pipeline.state.as_dict()["warmed"] == {"model": [1, 5]}
