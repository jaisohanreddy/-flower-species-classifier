"""Fine-tuned MobileNetV2: the existing Stage 3 system, delegated unchanged.

The gate, the entropy score and both thresholds are not reimplemented here.
open_set.load_system() is called with its default arguments and
FlowerSystem.classify() produces the decision; this module only maps that
result onto the API envelope and reads two public attributes (`gate` and
`embedder`) for warm-up. Nothing in open_set.py is modified, and no method is
added to open_set.METHODS.
"""
import open_set as osr
from api import config, integrity
from api.errors import IntegrityError
from api.pipelines.base import Pipeline, gate_step, step
from api.warmup import assert_shape, make_warm_batch


class Stage3MobileNetPipeline(Pipeline):

    id = config.STAGE3_MOBILENET
    display_name = "Fine-tuned MobileNetV2"
    description = ("A flower gate, then the fine-tuned five-class MobileNetV2, then "
                   "entropy-based uncertainty rejection.")
    rejection_capable = True

    def __init__(self, system=None):
        super().__init__()
        self.system = system
        self._sha256 = {}

    @classmethod
    def for_testing(cls, system):
        pipeline = cls(system=system)
        pipeline.state.integrity_verified = True
        pipeline.state.loaded = True
        return pipeline

    # ---------------------------------------------------------------- lifecycle
    def verify(self):
        self._sha256["open_set_config.json"] = integrity.verify_file(
            config.STAGE3_CONFIG_JSON, config.STAGE3_CONFIG_SHA256,
            "stage3 calibration config")
        self._sha256["flower_gate.keras"] = integrity.verify_file(
            config.GATE_MODEL, config.GATE_SHA256, "stage3 flower gate")
        self._sha256["flower_mobilenet_finetuned.keras"] = integrity.verify_file(
            config.FINETUNED_MODEL, config.FINETUNED_SHA256, "stage3 specialist")
        self._sha256["gate_threshold.json"] = integrity.verify_file(
            config.GATE_THRESHOLD_JSON, config.GATE_THRESHOLD_SHA256, "gate threshold file")

        integrity.read_threshold(config.GATE_THRESHOLD_JSON, ("threshold",),
                                 config.GATE_THRESHOLD, "stage3 gate threshold")
        integrity.read_threshold(config.STAGE3_CONFIG_JSON, ("thresholds", "entropy"),
                                 config.STAGE3_ENTROPY_THRESHOLD, "stage3 entropy threshold")
        integrity.verify_class_list(config.ROOT_CLASSES_JSON,
                                    config.EXPECTED_KNOWN5_CLASSES, "stage3 classes")

        selected = integrity.read_json(config.STAGE3_CONFIG_JSON).get("selected_method")
        if selected != "entropy":
            raise IntegrityError(
                f"stage3 calibration selects method {selected!r}, expected 'entropy'")

    def load(self):
        self.system = osr.load_system()
        if self.system.method != "entropy":
            raise IntegrityError(
                f"loaded Stage 3 system uses method {self.system.method!r}, expected 'entropy'")
        if self.system.gate_threshold != config.GATE_THRESHOLD:
            raise IntegrityError("loaded Stage 3 gate threshold differs from the audited value")
        if self.system.unknown_threshold != config.STAGE3_ENTROPY_THRESHOLD:
            raise IntegrityError("loaded Stage 3 entropy threshold differs from the audited value")
        if list(self.system.class_names) != config.EXPECTED_KNOWN5_CLASSES:
            raise IntegrityError("loaded Stage 3 class names differ from classes.json")

    def warm_up(self):
        """Warm the two models FlowerSystem.scores() actually calls.

        The forward pass goes through `embedder` (the two-output wrapper built
        by open_set.embedding_model), not `specialist`, so warming
        `specialist` would leave the used graph untraced. Both models are
        invoked directly, so the gate's own decision cannot skip either one.
        """
        batch = make_warm_batch()
        gate_out = self.system.gate.predict(batch, verbose=0)
        embedding, probabilities = self.system.embedder.predict(batch, verbose=0)
        return {
            "gate": assert_shape("stage3 gate", gate_out.shape, (1, 1)),
            "embedder_embedding": assert_shape(
                "stage3 embedder embedding", embedding.shape, (1, 1280)),
            "embedder_probabilities": assert_shape(
                "stage3 embedder probabilities", probabilities.shape, (1, 5)),
        }

    # ----------------------------------------------------------------- metadata
    @property
    def thresholds(self):
        return {
            "gate": config.GATE_THRESHOLD,
            "entropy": config.STAGE3_ENTROPY_THRESHOLD,
            "gate_source": "gate_threshold.json#threshold",
            "entropy_source": "open_set_data/stage3/open_set_config.json#thresholds.entropy",
        }

    @property
    def provenance(self):
        return {
            "model_checkpoint": "flower_mobilenet_finetuned.keras",
            "model_sha256": self._sha256.get(
                "flower_mobilenet_finetuned.keras", config.FINETUNED_SHA256),
            "gate_checkpoint": "flower_gate.keras",
            "gate_sha256": self._sha256.get("flower_gate.keras", config.GATE_SHA256),
            "class_names_source": "classes.json",
            "class_names": list(config.EXPECTED_KNOWN5_CLASSES),
            "score_definition": "softmax entropy in nats, probabilities clipped to [1e-12, 1]",
            "selected_method": "entropy",
            "implementation": "open_set.load_system() / FlowerSystem.classify (unmodified)",
        }

    @property
    def disclosures(self):
        return [
            ("This is the Stage 3 system. On its frozen test set it rejects only 17.1% "
             "of unseen flower species: most unknown flowers are confidently given a "
             "supported species name."),
            "Scores are raw softmax outputs, not calibrated probabilities.",
            config.LIVE_PREDICTION_DISCLOSURE,
        ]

    def outcome_explanation(self, outcome):
        if outcome == config.OUTCOME_NON_FLOWER:
            return ("The flower gate scored this image below its threshold, so the "
                    "system reports that it does not show a flower.")
        if outcome == config.OUTCOME_UNKNOWN_FLOWER:
            # Deliberately different from Specialist6: this model has no "other"
            # class, only a confidence measure.
            return ("The model recognised a flower but its five-class prediction was "
                    "too uncertain — softmax entropy above the calibrated threshold — "
                    "to name a species. It has no concept of 'another species', only "
                    "of low confidence.")
        return ("The flower gate accepted the image and the five-class prediction was "
                "confident enough to name this species.")

    # ------------------------------------------------------------------ predict
    def classify(self, batch):
        self.require_available()
        with self._lock:
            decided = self.system.classify(batch)[0]

        class_scores = [{"name": name, "score": float(score)}
                        for name, score in decided["class_scores"]]
        gate_rejected = decided["decision"] == osr.NON_FLOWER
        path = [gate_step(decided["gate_score"], decided["gate_threshold"], gate_rejected)]

        if gate_rejected:
            # Stage 3 always runs the specialist, so its scores exist even here.
            # They are context, never the verdict.
            return self._result(config.OUTCOME_NON_FLOWER, None, class_scores, path)

        unknown = decided["decision"] == osr.UNKNOWN_FLOWER
        path.append(step(
            "entropy",
            score_name="entropy",
            score=decided["unknown_score"],
            threshold=decided["unknown_threshold"],
            comparison=f"entropy > {float(decided['unknown_threshold'])!r}",
            rejected=unknown,
            rejects_as=config.OUTCOME_UNKNOWN_FLOWER,
        ))
        if unknown:
            return self._result(config.OUTCOME_UNKNOWN_FLOWER, None, class_scores, path)
        return self._result(config.OUTCOME_SPECIES, decided["species"], class_scores, path)


__all__ = ["Stage3MobileNetPipeline"]
