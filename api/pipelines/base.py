"""Shared scaffolding for the three pipelines: state, envelope and invariants.

The pipelines themselves share no inference code and no thresholds. What is
shared here is the response shape and the rules that keep decision_path
unambiguous.
"""
import logging
import threading

from api import config
from api.errors import (
    IntegrityError,
    InvariantViolation,
    MissingArtefact,
    PipelineUnavailable,
)

logger = logging.getLogger(__name__)

# Fixed, client-safe summaries for /api/health and /api/models. The exception
# type, message and traceback go to the server log only: a loader error can
# carry absolute paths or other filesystem details.
LOAD_ERROR_MESSAGES = {
    "verify": "Integrity verification failed.",
    "load": "Model loading failed.",
    "warm_up": "Warm-up failed.",
}
INTEGRITY_ERROR_MESSAGE = "A frozen artefact failed its integrity check."
MISSING_ARTEFACT_MESSAGE = "A required model or configuration file is missing. See the repository README."


class PipelineState:
    """What verification, loading and warm-up did, for /api/health."""

    def __init__(self):
        self.integrity_verified = False
        self.loaded = False
        self.warmed = None            # {model name: output shape} once warmed
        self.load_error = None        # fixed client-safe summary, never exception text

    @property
    def available(self):
        return self.integrity_verified and self.loaded and self.warmed is not None

    def as_dict(self):
        return {
            "integrity_verified": self.integrity_verified,
            "loaded": self.loaded,
            "warmed": (None if self.warmed is None
                       else {name: list(shape) for name, shape in self.warmed.items()}),
            "load_error": self.load_error,
        }


def step(name, *, score_name=None, score=None, threshold=None,
         comparison=None, rejected=False, rejects_as=None):
    """One entry in decision_path.

    `rejected` is true if and only if this step's comparison was true and this
    step therefore rejected the image. It never means "this check ran": steps
    that did not run are absent from the array entirely.
    """
    return {
        "step": name,
        "score_name": score_name,
        "score": None if score is None else float(score),
        "threshold": None if threshold is None else float(threshold),
        "comparison": comparison,
        "rejected": bool(rejected),
        "rejects_as": rejects_as,
    }


def gate_step(score, threshold, rejected):
    return step(
        "flower_gate",
        score_name="gate_score",
        score=score,
        threshold=threshold,
        comparison=f"gate_score < {threshold!r}",
        rejected=rejected,
        rejects_as=config.OUTCOME_NON_FLOWER,
    )


def argmax_step():
    """The Augmented CNN's only step. It can never reject."""
    return step("argmax", comparison="top of five classes; no gate and no rejection")


def ranked_scores(class_names, probabilities):
    """[{name, score}] sorted from most to least likely."""
    pairs = sorted(zip(class_names, (float(p) for p in probabilities)),
                   key=lambda item: item[1], reverse=True)
    return [{"name": name, "score": score} for name, score in pairs]


def check_invariants(result):
    """Enforce the decision_path rules. A violation is a programming error."""
    path = result["decision_path"]
    rejecting = [i for i, entry in enumerate(path) if entry["rejected"]]
    if len(rejecting) > 1:
        raise InvariantViolation("more than one decision_path step reports rejected=true")
    if rejecting:
        index = rejecting[0]
        if index != len(path) - 1:
            raise InvariantViolation("the rejecting step is not the last decision_path entry")
        if result["outcome"] != path[index]["rejects_as"]:
            raise InvariantViolation(
                f"outcome {result['outcome']!r} does not match the rejecting step's "
                f"rejects_as {path[index]['rejects_as']!r}"
            )
        if result["species"] is not None:
            raise InvariantViolation("a rejected image must not carry a species")
    else:
        if result["outcome"] != config.OUTCOME_SPECIES:
            raise InvariantViolation(
                f"no step rejected, so outcome must be {config.OUTCOME_SPECIES!r}, "
                f"got {result['outcome']!r}"
            )
        if not result["species"]:
            raise InvariantViolation("outcome 'species' requires a species name")
    return result


class Pipeline:
    """One model chain. Subclasses own their own models, thresholds and lock."""

    id = None
    display_name = None
    description = None
    rejection_capable = True
    pre_selection_caution = None

    def __init__(self):
        self.state = PipelineState()
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- lifecycle
    def verify(self):
        """Check every frozen artefact this pipeline depends on."""
        raise NotImplementedError

    def load(self):
        """Load the models. Called after verify()."""
        raise NotImplementedError

    def warm_up(self):
        """Invoke every owned model directly. Returns {name: output shape}."""
        raise NotImplementedError

    def prepare(self):
        """verify -> load -> warm_up, recording state and never raising.

        On failure the full exception is logged server-side, and the state
        keeps only a fixed message naming the failed phase.
        """
        phase = "verify"
        try:
            self.verify()
            self.state.integrity_verified = True
            phase = "load"
            self.load()
            self.state.loaded = True
            phase = "warm_up"
            self.state.warmed = self.warm_up()
            self.state.load_error = None
        except Exception as error:                     # logged, then recorded; never raised
            logger.exception("pipeline %s failed during %s", self.id, phase)
            if isinstance(error, MissingArtefact):
                self.state.load_error = MISSING_ARTEFACT_MESSAGE
            elif isinstance(error, IntegrityError):
                self.state.load_error = INTEGRITY_ERROR_MESSAGE
            else:
                self.state.load_error = LOAD_ERROR_MESSAGES[phase]
        return self.state.available

    def require_available(self):
        if not self.state.available:
            raise PipelineUnavailable(self.id)

    # ----------------------------------------------------------------- metadata
    @property
    def thresholds(self):
        return {}

    @property
    def provenance(self):
        return {}

    @property
    def disclosures(self):
        return []

    def outcome_explanation(self, outcome):
        """Pipeline-specific wording. The enum is shared; the wording is not."""
        raise NotImplementedError

    def descriptor(self):
        """Static metadata for /api/models. Touches no model."""
        return {
            "id": self.id,
            "display_name": self.display_name,
            "description": self.description,
            "rejection_capable": self.rejection_capable,
            "pre_selection_caution": self.pre_selection_caution,
            "thresholds": self.thresholds,
            "disclosures": self.disclosures,
            "state": self.state.as_dict(),
        }

    # ------------------------------------------------------------------ results
    def _result(self, outcome, species, class_scores, decision_path):
        return check_invariants({
            "pipeline": self.id,
            "display_name": self.display_name,
            "rejection_capable": self.rejection_capable,
            "outcome": outcome,
            "outcome_explanation": self.outcome_explanation(outcome),
            "species": species,
            "class_scores": class_scores,
            "decision_path": decision_path,
            "thresholds": self.thresholds,
            "provenance": self.provenance,
            "disclosures": self.disclosures,
        })

    def classify(self, batch):
        raise NotImplementedError
