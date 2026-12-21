"""Decision logic for the three pipelines, and the decision_path contract.

Stand-in models drive the real pipeline code, so these tests need no weights
and no dataset.
"""
import numpy as np
import pytest
from api_stubs import (
    FIVE_PROBS,
    GATE_T,
    KNOWN5_CLASSES,
    OTHER_NOT_TOP_PROBS,
    OTHER_TOP_BUT_AT_THRESHOLD,
    P_OTHER_T,
    SPECIALIST6_CLASSES,
    SPECIES_PROBS,
    UNKNOWN_PROBS,
    StubModel,
    StubStage3System,
    make_ready,
    stage3_decision,
)

import open_set as osr
from api import config
from api.errors import IntegrityError, InvariantViolation, PipelineUnavailable
from api.pipelines import (
    AugmentedCnnPipeline,
    Specialist6Pipeline,
    Stage3MobileNetPipeline,
)
from api.pipelines.base import check_invariants

BATCH = np.zeros((1, 128, 128, 3), np.float32)


def specialist6(probs=SPECIES_PROBS, gate_score=0.97, class_names=None,
                p_other_threshold=P_OTHER_T):
    return make_ready(Specialist6Pipeline.for_testing(
        gate=StubModel([[gate_score]]),
        model=StubModel([probs]),
        class_names=class_names or SPECIALIST6_CLASSES,
        gate_threshold=GATE_T,
        p_other_threshold=p_other_threshold,
    ))


def stage3(decision=osr.SUPPORTED, **kwargs):
    return make_ready(Stage3MobileNetPipeline.for_testing(
        StubStage3System(stage3_decision(decision, **kwargs))))


def augmented_cnn():
    return make_ready(AugmentedCnnPipeline.for_testing(
        StubModel([FIVE_PROBS]), KNOWN5_CLASSES))


# ============================================================ Specialist6 rules

def test_specialist6_accepts_and_names_the_top_supported_species():
    result = specialist6().classify(BATCH)
    assert result["outcome"] == config.OUTCOME_SPECIES
    assert result["species"] == "rose"
    assert result["class_scores"][0]["name"] == "rose"
    assert len(result["class_scores"]) == len(SPECIALIST6_CLASSES)


def test_specialist6_rejects_when_p_other_is_above_the_threshold():
    result = specialist6(UNKNOWN_PROBS).classify(BATCH)
    assert result["outcome"] == config.OUTCOME_UNKNOWN_FLOWER
    assert result["species"] is None
    assert result["class_scores"][0]["name"] == "other"


def test_specialist6_gate_rejection_returns_no_class_scores_and_never_runs_the_model():
    pipeline = specialist6(gate_score=0.0621)
    model_calls_before = pipeline.model.calls          # warm-up already ran it once
    result = pipeline.classify(BATCH)
    assert result["outcome"] == config.OUTCOME_NON_FLOWER
    assert result["species"] is None
    assert result["class_scores"] == []
    assert pipeline.model.calls == model_calls_before, "the six-class model must not run"
    assert len(result["decision_path"]) == 1


def test_specialist6_gate_score_equal_to_the_threshold_is_accepted():
    result = specialist6(gate_score=GATE_T).classify(BATCH)
    assert result["outcome"] != config.OUTCOME_NON_FLOWER


def test_specialist6_gate_score_one_ulp_below_the_threshold_is_rejected():
    # Stepped in float32, the dtype a Keras model actually outputs.
    just_below = float(np.nextafter(np.float32(GATE_T), np.float32(0)))
    assert just_below < GATE_T
    result = specialist6(gate_score=just_below).classify(BATCH)
    assert result["outcome"] == config.OUTCOME_NON_FLOWER


def test_specialist6_p_other_equal_to_the_threshold_is_accepted():
    probs = list(SPECIES_PROBS)
    probs[-1] = P_OTHER_T                       # exact in float32, so == holds
    result = specialist6(probs).classify(BATCH)
    assert result["decision_path"][-1]["score"] == P_OTHER_T
    assert result["outcome"] == config.OUTCOME_SPECIES
    assert result["decision_path"][-1]["rejected"] is False


def test_specialist6_p_other_one_ulp_above_the_threshold_is_rejected():
    probs = list(SPECIES_PROBS)
    probs[-1] = float(np.nextafter(np.float32(P_OTHER_T), np.float32(1)))
    assert probs[-1] > P_OTHER_T
    result = specialist6(probs).classify(BATCH)
    assert result["outcome"] == config.OUTCOME_UNKNOWN_FLOWER


def test_specialist6_species_is_argmax_over_supported_classes_only():
    """'other' may be the overall top column and still not be the answer."""
    result = specialist6(OTHER_TOP_BUT_AT_THRESHOLD).classify(BATCH)
    assert result["class_scores"][0]["name"] == "other"      # top overall
    assert result["outcome"] == config.OUTCOME_SPECIES       # but at the threshold
    assert result["species"] == "rose"                       # named from the five


def test_specialist6_rejects_when_other_is_above_threshold_but_not_the_top_class():
    """The calibrated rule rejects more than a plain top-class rule would."""
    result = specialist6(OTHER_NOT_TOP_PROBS).classify(BATCH)
    assert result["class_scores"][0]["name"] == "rose"       # top overall is a species
    assert result["outcome"] == config.OUTCOME_UNKNOWN_FLOWER


def test_specialist6_derives_indices_from_the_class_list():
    pipeline = specialist6()
    assert pipeline.other_index == SPECIALIST6_CLASSES.index("other")
    assert [int(i) for i in pipeline.known_index] == [0, 1, 2, 3, 4]
    assert pipeline.provenance["other_index_derivation"].startswith('classes.json.index("other")')


def test_specialist6_uses_the_derived_index_not_a_fixed_position():
    """With 'other' moved to the front, the same probabilities still decide."""
    names = ["other"] + KNOWN5_CLASSES
    probs = [0.7412, 0.0182, 0.0041, 0.1803, 0.0061, 0.0501]   # other first
    pipeline = make_ready(Specialist6Pipeline.for_testing(
        gate=StubModel([[0.97]]), model=StubModel([probs]), class_names=names,
        gate_threshold=GATE_T, p_other_threshold=P_OTHER_T))
    assert pipeline.other_index == 0
    assert [int(i) for i in pipeline.known_index] == [1, 2, 3, 4, 5]
    assert pipeline.classify(BATCH)["outcome"] == config.OUTCOME_UNKNOWN_FLOWER


def test_specialist6_refuses_a_class_list_without_an_other_class():
    with pytest.raises(IntegrityError, match="no 'other' class|contain no"):
        Specialist6Pipeline(class_names=KNOWN5_CLASSES)


def test_specialist6_refuses_supported_classes_that_do_not_match_classes_json():
    with pytest.raises(IntegrityError, match="do not match classes.json"):
        Specialist6Pipeline(class_names=["daisy", "rose", "dandelion",
                                         "sunflower", "tulip", "other"])


def test_specialist6_source_contains_no_hard_coded_class_index():
    source = (config.BASE_DIR / "api" / "pipelines" / "specialist6.py").read_text()
    for forbidden in ("[5]", "[:5]", "[5:]"):
        assert forbidden not in source, f"hard-coded index {forbidden} in specialist6.py"
    assert 'names.index(config.OTHER_CLASS_NAME)' in source


# ====================================================== Stage 3 result mapping

@pytest.mark.parametrize("decision, outcome", [
    (osr.SUPPORTED, config.OUTCOME_SPECIES),
    (osr.UNKNOWN_FLOWER, config.OUTCOME_UNKNOWN_FLOWER),
    (osr.NON_FLOWER, config.OUTCOME_NON_FLOWER),
])
def test_stage3_maps_each_decision_onto_the_envelope(decision, outcome):
    result = stage3(decision).classify(BATCH)
    assert result["outcome"] == outcome
    assert (result["species"] is None) == (outcome != config.OUTCOME_SPECIES)


def test_stage3_delegates_rather_than_reimplementing():
    pipeline = stage3()
    pipeline.classify(BATCH)
    assert pipeline.system.classify_calls == 1


def test_stage3_keeps_its_five_class_scores_even_when_the_gate_rejects():
    result = stage3(osr.NON_FLOWER, gate_score=0.01).classify(BATCH)
    assert len(result["class_scores"]) == len(KNOWN5_CLASSES)
    assert len(result["decision_path"]) == 1


def test_stage3_entropy_step_is_present_once_the_gate_accepts():
    path = stage3(osr.UNKNOWN_FLOWER).classify(BATCH)["decision_path"]
    assert [entry["step"] for entry in path] == ["flower_gate", "entropy"]
    assert path[-1]["rejected"] is True


def test_importing_the_api_does_not_change_open_set_methods():
    assert osr.METHODS == ("msp", "margin", "entropy", "mahalanobis", "knn")
    assert "p_other" not in osr.METHODS


# ======================================================== Augmented CNN rules

def test_augmented_cnn_always_returns_a_species():
    result = augmented_cnn().classify(BATCH)
    assert result["outcome"] == config.OUTCOME_SPECIES
    assert result["species"] == "tulip"
    assert result["rejection_capable"] is False
    assert result["thresholds"] == {}


def test_augmented_cnn_has_one_non_rejecting_step():
    path = augmented_cnn().classify(BATCH)["decision_path"]
    assert len(path) == 1
    assert path[0]["step"] == "argmax"
    assert path[0]["rejected"] is False
    assert path[0]["rejects_as"] is None
    assert path[0]["threshold"] is None


def test_augmented_cnn_states_its_lack_of_rejection_before_selection():
    caution = AugmentedCnnPipeline.pre_selection_caution
    assert "no rejection" in caution.lower()
    assert "every image" in caution.lower()


# ============================================== decision_path invariants, shared

ALL = [
    ("specialist6 species", lambda: specialist6().classify(BATCH)),
    ("specialist6 unknown", lambda: specialist6(UNKNOWN_PROBS).classify(BATCH)),
    ("specialist6 non_flower", lambda: specialist6(gate_score=0.01).classify(BATCH)),
    ("stage3 species", lambda: stage3(osr.SUPPORTED).classify(BATCH)),
    ("stage3 unknown", lambda: stage3(osr.UNKNOWN_FLOWER).classify(BATCH)),
    ("stage3 non_flower", lambda: stage3(osr.NON_FLOWER).classify(BATCH)),
    ("augmented_cnn species", lambda: augmented_cnn().classify(BATCH)),
]


@pytest.mark.parametrize("label, make", ALL, ids=[a[0] for a in ALL])
def test_decision_path_invariants_hold(label, make):
    result = make()
    path = result["decision_path"]
    rejecting = [i for i, entry in enumerate(path) if entry["rejected"]]
    assert len(rejecting) <= 1
    if rejecting:
        assert rejecting[0] == len(path) - 1
        assert result["outcome"] == path[-1]["rejects_as"]
        assert result["species"] is None
    else:
        assert result["outcome"] == config.OUTCOME_SPECIES
        assert result["species"]
    for entry in path:
        assert isinstance(entry["rejected"], bool)
        assert set(entry) == {"step", "score_name", "score", "threshold",
                              "comparison", "rejected", "rejects_as"}
        assert "passed" not in entry


@pytest.mark.parametrize("label, make", ALL, ids=[a[0] for a in ALL])
def test_comparison_text_states_the_threshold_actually_applied(label, make):
    for entry in make()["decision_path"]:
        if entry["threshold"] is not None:
            assert repr(entry["threshold"]) in entry["comparison"]
            assert entry["score_name"] in entry["comparison"]


def test_check_invariants_rejects_two_rejecting_steps():
    with pytest.raises(InvariantViolation, match="more than one"):
        check_invariants({
            "outcome": config.OUTCOME_UNKNOWN_FLOWER, "species": None,
            "decision_path": [
                {"rejected": True, "rejects_as": config.OUTCOME_NON_FLOWER},
                {"rejected": True, "rejects_as": config.OUTCOME_UNKNOWN_FLOWER}]})


def test_check_invariants_rejects_an_outcome_that_contradicts_the_path():
    with pytest.raises(InvariantViolation, match="does not match"):
        check_invariants({
            "outcome": config.OUTCOME_UNKNOWN_FLOWER, "species": None,
            "decision_path": [{"rejected": True, "rejects_as": config.OUTCOME_NON_FLOWER}]})


def test_check_invariants_requires_a_species_when_nothing_rejected():
    with pytest.raises(InvariantViolation, match="requires a species"):
        check_invariants({
            "outcome": config.OUTCOME_SPECIES, "species": None,
            "decision_path": [{"rejected": False, "rejects_as": None}]})


# ============================================ wording, naming and independence

def test_selector_names_carry_no_stage_numbers():
    for pipeline_class in (Specialist6Pipeline, Stage3MobileNetPipeline, AugmentedCnnPipeline):
        assert "Stage" not in pipeline_class.display_name
    assert Specialist6Pipeline.display_name == "Specialist6"
    assert Stage3MobileNetPipeline.display_name == "Fine-tuned MobileNetV2"
    assert AugmentedCnnPipeline.display_name == "Augmented CNN (five-class baseline)"


def test_unknown_flower_wording_describes_each_mechanism_differently():
    four = specialist6().outcome_explanation(config.OUTCOME_UNKNOWN_FLOWER)
    three = stage3().outcome_explanation(config.OUTCOME_UNKNOWN_FLOWER)
    assert four != three
    assert "other flower" in four and "entropy" not in four
    assert "entropy" in three and "low confidence" in three


def test_threshold_keys_are_disjoint_between_the_two_rejecting_pipelines():
    four = set(specialist6().thresholds)
    three = set(stage3().thresholds)
    assert "p_other" in four and "p_other" not in three
    assert "entropy" in three and "entropy" not in four


def test_the_same_batch_through_all_three_gives_independent_results():
    results = [specialist6().classify(BATCH), stage3().classify(BATCH),
               augmented_cnn().classify(BATCH)]
    assert [len(r["class_scores"]) for r in results] == [6, 5, 5]
    assert [r["pipeline"] for r in results] == [
        config.SPECIALIST6, config.STAGE3_MOBILENET, config.AUGMENTED_CNN]


def test_an_unprepared_pipeline_refuses_to_classify():
    pipeline = Specialist6Pipeline.for_testing(
        gate=StubModel([[0.97]]), model=StubModel([SPECIES_PROBS]),
        class_names=SPECIALIST6_CLASSES, gate_threshold=GATE_T, p_other_threshold=P_OTHER_T)
    assert pipeline.state.available is False            # never warmed
    with pytest.raises(PipelineUnavailable):
        pipeline.classify(BATCH)
