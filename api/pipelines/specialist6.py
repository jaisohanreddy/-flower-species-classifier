"""Specialist6: the Stage 4 six-class model behind the existing flower gate.

The decision rule is the one frozen in the project's own calibration and
evaluation code (open_set_data/stage4/calibrate_specialist6_r2.py and
evaluate_stage4_r2.py):

    gate_score < gate threshold          -> non_flower (the model never runs)
    P(other)   > seed threshold          -> unknown_flower
    otherwise  species = argmax over the supported-class indices only

Three details this gets deliberately right:

* The score is P(other) at an index DERIVED from the checkpoint's own
  classes.json, never a hard-coded position.
* Rejection is strictly greater-than, so a score equal to the threshold is
  accepted, matching open_set.is_unknown.
* The accepted species is the argmax over the supported classes only. The
  "other" column is excluded from that argmax, not merely deprioritised, so an
  image whose overall top class is "other" but whose P(other) is at or below
  the threshold is still accepted and named from the supported species.

The argmax-over-all-classes "top class" rule is NOT implemented: it is a
different, uncalibrated rule (known_val false rejection 1.70% against the
calibrated 5.11%) and would be a different system.

This pipeline holds its own flower gate instance rather than borrowing the
Stage 3 system's, so the three pipelines stay independent.
"""
import numpy as np

from api import config, integrity
from api.errors import IntegrityError
from api.pipelines.base import Pipeline, gate_step, ranked_scores, step
from api.warmup import assert_shape, make_warm_batch


class Specialist6Pipeline(Pipeline):

    id = config.SPECIALIST6
    display_name = "Specialist6"
    description = ("A flower gate, then a six-class model with an explicit "
                   "'other flower' class trained on other species.")
    rejection_capable = True

    def __init__(self, gate=None, model=None, class_names=None,
                 gate_threshold=None, p_other_threshold=None):
        super().__init__()
        self.gate = gate
        self.model = model
        self.class_names = list(class_names) if class_names else None
        self.gate_threshold = gate_threshold
        self.p_other_threshold = p_other_threshold
        self.other_index = None
        self.known_index = None
        self._sha256 = {}
        if self.class_names:
            self._derive_indices()

    @classmethod
    def for_testing(cls, gate, model, class_names, gate_threshold, p_other_threshold):
        pipeline = cls(gate=gate, model=model, class_names=class_names,
                       gate_threshold=gate_threshold, p_other_threshold=p_other_threshold)
        pipeline.state.integrity_verified = True
        pipeline.state.loaded = True
        return pipeline

    # ------------------------------------------------------- index derivation
    def _derive_indices(self):
        """Resolve the 'other' column and the supported columns from the names."""
        names = self.class_names
        if config.OTHER_CLASS_NAME not in names:
            raise IntegrityError(
                f"specialist6 class names {names} contain no "
                f"{config.OTHER_CLASS_NAME!r} class")
        self.other_index = names.index(config.OTHER_CLASS_NAME)
        self.known_index = np.asarray(
            [i for i, name in enumerate(names) if name != config.OTHER_CLASS_NAME],
            dtype=np.intp)
        supported = [names[i] for i in self.known_index]
        if supported != config.EXPECTED_KNOWN5_CLASSES:
            raise IntegrityError(
                f"specialist6 supported classes {supported} do not match classes.json "
                f"{config.EXPECTED_KNOWN5_CLASSES}")

    # ---------------------------------------------------------------- lifecycle
    def verify(self):
        self._sha256["specialist6.keras"] = integrity.verify_file(
            config.SPECIALIST6_MODEL, config.SPECIALIST6_SHA256,
            "specialist6 seed 42 checkpoint")
        self._sha256["calibration_specialist6_r2.json"] = integrity.verify_file(
            config.SPECIALIST6_CALIBRATION_JSON, config.SPECIALIST6_CALIBRATION_SHA256,
            "specialist6 calibration")
        self._sha256["flower_gate.keras"] = integrity.verify_file(
            config.GATE_MODEL, config.GATE_SHA256, "specialist6 flower gate")
        self._sha256["gate_threshold.json"] = integrity.verify_file(
            config.GATE_THRESHOLD_JSON, config.GATE_THRESHOLD_SHA256, "gate threshold file")

        self.gate_threshold = integrity.read_threshold(
            config.GATE_THRESHOLD_JSON, ("threshold",),
            config.GATE_THRESHOLD, "specialist6 gate threshold")
        self.p_other_threshold = integrity.read_threshold(
            config.SPECIALIST6_CALIBRATION_JSON,
            ("seeds", str(config.SPECIALIST6_SEED), "threshold"),
            config.SPECIALIST6_P_OTHER_THRESHOLD, "specialist6 P(other) threshold")

        calibration = integrity.read_json(config.SPECIALIST6_CALIBRATION_JSON)
        recorded = calibration["seeds"][str(config.SPECIALIST6_SEED)]["model_sha256"]
        if recorded != self._sha256["specialist6.keras"]:
            raise IntegrityError(
                "specialist6 checkpoint does not match the hash recorded in its "
                "own calibration file")

        self.class_names = integrity.verify_class_list(
            config.SPECIALIST6_CLASSES_JSON, config.EXPECTED_SPECIALIST6_CLASSES,
            "specialist6 classes")
        integrity.verify_class_list(
            config.ROOT_CLASSES_JSON, config.EXPECTED_KNOWN5_CLASSES,
            "specialist6 supported classes")
        self._derive_indices()

    def load(self):
        import tensorflow as tf
        self.gate = tf.keras.models.load_model(config.GATE_MODEL, compile=False)
        integrity.verify_output_shape(self.gate, (1,), "specialist6 flower gate")
        # predict.load_model_and_classes is not usable here: it compares the
        # output width against the five-entry root classes.json and would
        # refuse a six-class checkpoint.
        self.model = tf.keras.models.load_model(config.SPECIALIST6_MODEL, compile=False)
        integrity.verify_output_width(
            self.model, len(self.class_names), "specialist6 checkpoint")

    def warm_up(self):
        """Invoke both owned models directly, independent of any gate decision."""
        batch = make_warm_batch()
        gate_out = self.gate.predict(batch, verbose=0)
        model_out = self.model.predict(batch, verbose=0)
        return {
            "gate": assert_shape("specialist6 gate", gate_out.shape, (1, 1)),
            "specialist6": assert_shape(
                "specialist6 model", model_out.shape, (1, len(self.class_names))),
        }

    # ----------------------------------------------------------------- metadata
    @property
    def thresholds(self):
        return {
            "gate": self.gate_threshold,
            "p_other": self.p_other_threshold,
            "gate_source": "gate_threshold.json#threshold",
            "p_other_source": ("open_set_data/stage4/calibration_specialist6_r2.json"
                               f"#seeds.{config.SPECIALIST6_SEED}.threshold"),
        }

    @property
    def provenance(self):
        return {
            "model_checkpoint": ("open_set_data/stage4/runs_r2/specialist6/"
                                 f"seed_{config.SPECIALIST6_SEED}/specialist6.keras"),
            "model_sha256": self._sha256.get("specialist6.keras", config.SPECIALIST6_SHA256),
            "gate_checkpoint": "flower_gate.keras",
            "gate_sha256": self._sha256.get("flower_gate.keras", config.GATE_SHA256),
            "seed": config.SPECIALIST6_SEED,
            "seed_aggregation": "none",
            "class_names_source": ("open_set_data/stage4/runs_r2/specialist6/"
                                   f"seed_{config.SPECIALIST6_SEED}/classes.json"),
            "class_names": list(self.class_names or config.EXPECTED_SPECIALIST6_CLASSES),
            "other_index": None if self.other_index is None else int(self.other_index),
            "other_index_derivation": ('classes.json.index("other") - resolved at load, '
                                       "not hard-coded"),
            "known_indices": ([] if self.known_index is None
                              else [int(i) for i in self.known_index]),
            "score_definition": "P(other) = softmax probability at the derived other index",
            "species_rule": ("argmax over the supported-class indices only; the other "
                             "index is excluded"),
        }

    @property
    def disclosures(self):
        return [
            ("No independent end-to-end evaluation exists for the flower gate plus "
             "Specialist6 combination. The only gated measurement uses unknown_test, "
             "which was already evaluated once in Stage 3 - a second use, not an "
             "untouched independent test."),
            ("All 'other flower' training, validation and test images come from Oxford "
             "102 and all supported-species images from Kaggle, so a dataset-source "
             "effect cannot be ruled out."),
            ("Difficult look-alike species are not reliably rejected; nine of the "
             "hardest were deliberately held out of the experiment."),
            ("The known validation set was used both for early stopping and for "
             "calibrating this threshold, so its 5% false-rejection target is "
             "optimistic."),
            ("Specialist6 alone cannot reject non-flowers: 'other' means another "
             "flower. The flower gate in front of it is what rejects non-flowers."),
            config.LIVE_PREDICTION_DISCLOSURE,
        ]

    def outcome_explanation(self, outcome):
        if outcome == config.OUTCOME_NON_FLOWER:
            return ("The flower gate scored this image below its threshold, so the "
                    "six-class model was never run. Specialist6 on its own cannot "
                    "reject non-flowers; the gate is what does that.")
        if outcome == config.OUTCOME_UNKNOWN_FLOWER:
            # Deliberately different from the Stage 3 wording: this model has an
            # explicit class for other species, not a confidence measure.
            return ("The model recognised a flower and assigned enough probability to "
                    "its explicit 'other flower' class, meaning a species outside the "
                    "five it supports.")
        return ("The flower gate accepted the image, the 'other flower' probability "
                "stayed at or below the calibrated threshold, and this was the most "
                "likely of the supported species.")

    # ------------------------------------------------------------------ predict
    def classify(self, batch):
        self.require_available()
        with self._lock:
            gate_score = float(self.gate.predict(batch, verbose=0).ravel()[0])
            if gate_score < self.gate_threshold:        # equal to threshold is accepted
                # The six-class model genuinely never runs, so there are no scores.
                return self._result(
                    config.OUTCOME_NON_FLOWER, None, [],
                    [gate_step(gate_score, self.gate_threshold, True)])
            probabilities = self.model.predict(batch, verbose=0)[0]

        p_other = float(probabilities[self.other_index])
        rejected = p_other > self.p_other_threshold     # strictly greater
        path = [
            gate_step(gate_score, self.gate_threshold, False),
            step("p_other",
                 score_name="p_other",
                 score=p_other,
                 threshold=self.p_other_threshold,
                 comparison=f"p_other > {float(self.p_other_threshold)!r}",
                 rejected=rejected,
                 rejects_as=config.OUTCOME_UNKNOWN_FLOWER),
        ]
        class_scores = ranked_scores(self.class_names, probabilities)
        if rejected:
            return self._result(config.OUTCOME_UNKNOWN_FLOWER, None, class_scores, path)

        supported = probabilities[self.known_index]
        species = self.class_names[int(self.known_index[int(np.argmax(supported))])]
        return self._result(config.OUTCOME_SPECIES, species, class_scores, path)


__all__ = ["Specialist6Pipeline"]
