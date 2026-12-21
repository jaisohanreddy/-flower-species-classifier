"""Augmented CNN (five-class baseline): closed-set classification, no rejection.

This is flower_model_v2.keras from train.py: a CNN trained from scratch with
augmentation. It has no flower gate and no rejection step, so every image it
sees receives one of five flower species, including photographs with no flower
in them. That is the point of offering it, and it is why its caution is shown
before the model can be selected.
"""
from api import config, integrity
from api.pipelines.base import Pipeline, argmax_step, ranked_scores
from api.warmup import assert_shape, make_warm_batch
from predict import load_model_and_classes, rank_scores


class AugmentedCnnPipeline(Pipeline):

    id = config.AUGMENTED_CNN
    display_name = "Augmented CNN (five-class baseline)"
    description = ("A CNN trained from scratch with augmentation. Classifies every "
                   "image as one of five species; it cannot reject anything.")
    rejection_capable = False
    pre_selection_caution = (
        "No flower gate and no rejection: every image receives one of five flower "
        "species, including photographs with no flower in them."
    )

    def __init__(self, model=None, class_names=None):
        super().__init__()
        self.model = model
        self.class_names = list(class_names) if class_names else None
        self._sha256 = None

    @classmethod
    def for_testing(cls, model, class_names):
        pipeline = cls(model=model, class_names=class_names)
        pipeline.state.integrity_verified = True
        pipeline.state.loaded = True
        return pipeline

    # ---------------------------------------------------------------- lifecycle
    def verify(self):
        self._sha256 = integrity.verify_file(
            config.AUGMENTED_CNN_MODEL, config.AUGMENTED_CNN_SHA256, "augmented_cnn checkpoint")
        integrity.verify_class_list(
            config.ROOT_CLASSES_JSON, config.EXPECTED_KNOWN5_CLASSES, "augmented_cnn classes")

    def load(self):
        self.model, self.class_names = load_model_and_classes(config.AUGMENTED_CNN_MODEL)
        integrity.verify_output_width(
            self.model, len(config.EXPECTED_KNOWN5_CLASSES), "augmented_cnn checkpoint")

    def warm_up(self):
        shape = tuple(self.model.predict(make_warm_batch(), verbose=0).shape)
        return {"model": assert_shape("augmented_cnn model", shape, (1, 5))}

    # ----------------------------------------------------------------- metadata
    @property
    def provenance(self):
        return {
            "model_checkpoint": "flower_model_v2.keras",
            "model_sha256": self._sha256 or config.AUGMENTED_CNN_SHA256,
            "class_names_source": "classes.json",
            "class_names": list(self.class_names or config.EXPECTED_KNOWN5_CLASSES),
            "score_definition": "softmax over five classes",
            "architecture": "3x[Conv+MaxPool] -> Flatten -> Dense(128) -> Dropout(0.3) -> Dense(5)",
            "frozen_test_accuracy_source": "results/evaluation_cnn.json",
        }

    @property
    def disclosures(self):
        return [
            ("This baseline has no flower gate and no rejection step: every image "
             "receives one of five flower species, including photographs that contain "
             "no flower at all."),
            ("Frozen test accuracy 0.7407 on 648 images (results/evaluation_cnn.json) "
             "- a fixed test set, not a statement about your image."),
            config.LIVE_PREDICTION_DISCLOSURE,
        ]

    def outcome_explanation(self, outcome):
        if outcome != config.OUTCOME_SPECIES:
            raise AssertionError(f"{self.id} cannot produce outcome {outcome!r}")
        return ("The most likely of five species. This model has no gate and no "
                "rejection step, so this is the closest of five labels rather than "
                "a judgement that the image shows a flower at all.")

    # ------------------------------------------------------------------ predict
    def classify(self, batch):
        self.require_available()
        with self._lock:
            ranked = rank_scores(self.model, self.class_names, batch)
        class_scores = [{"name": name, "score": float(score)} for name, score in ranked]
        return self._result(
            outcome=config.OUTCOME_SPECIES,
            species=class_scores[0]["name"],
            class_scores=class_scores,
            decision_path=[argmax_step()],
        )


__all__ = ["AugmentedCnnPipeline", "ranked_scores"]
