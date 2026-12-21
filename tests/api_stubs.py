"""Duck-typed stand-ins for the API tests: no Keras, no weights, no dataset.

Every pipeline calls its models through `.predict(batch, verbose=0)`, so a
small object with that method is enough to drive the real decision logic, and
the call counters let a test prove which models actually ran.
"""
import numpy as np

import open_set as osr
from api import config

SPECIALIST6_CLASSES = list(config.EXPECTED_SPECIALIST6_CLASSES)
KNOWN5_CLASSES = list(config.EXPECTED_KNOWN5_CLASSES)

# Thresholds must be exactly representable in float32: model outputs are
# float32, and a boundary test is meaningless if casting the probability moves
# it across the threshold. 0.5 and 0.25 are exact in both float32 and float64.
GATE_T = 0.5
P_OTHER_T = 0.25
ENTROPY_T = 0.9

# other = 0.0041 (<= P_OTHER_T) -> accepted; rose is the top supported class
SPECIES_PROBS = [0.0121, 0.0067, 0.9312, 0.0402, 0.0057, 0.0041]
# other = 0.7412 (> P_OTHER_T) -> rejected as unknown
UNKNOWN_PROBS = [0.0182, 0.0041, 0.1803, 0.0061, 0.0501, 0.7412]
# other = 0.4000 (> P_OTHER_T) but rose is the overall argmax
OTHER_NOT_TOP_PROBS = [0.0300, 0.0200, 0.5000, 0.0300, 0.0200, 0.4000]
# other = 0.2500 (== P_OTHER_T) -> accepted, even though it is the top column
OTHER_TOP_BUT_AT_THRESHOLD = [0.1000, 0.0800, 0.2400, 0.1800, 0.1500, 0.2500]

FIVE_PROBS = [0.1402, 0.0703, 0.2614, 0.0460, 0.4821]      # tulip wins


class StubModel:
    """Fixed-output stand-in that counts how many times it was invoked."""

    def __init__(self, output):
        self.output = np.asarray(output, dtype=np.float32)
        self.calls = 0

    def set_output(self, output):
        self.output = np.asarray(output, dtype=np.float32)

    def predict(self, batch, verbose=0):
        self.calls += 1
        return self.output


class StubEmbedder:
    """Two-output stand-in, like open_set.embedding_model's wrapper."""

    def __init__(self):
        self.calls = 0

    def predict(self, batch, verbose=0):
        self.calls += 1
        return [np.zeros((1, 1280), np.float32), np.zeros((1, 5), np.float32)]


class StubStage3System:
    """Stand-in for open_set.FlowerSystem, with the attributes warm-up reads."""

    def __init__(self, decided):
        self.decided = decided
        self.gate = StubModel([[0.99]])
        self.embedder = StubEmbedder()
        self.classify_calls = 0

    def predict_as(self, decided):
        self.decided = decided

    def classify(self, batch):
        self.classify_calls += 1
        return [dict(self.decided)]


def stage3_decision(decision, *, gate_score=0.99, unknown_score=0.4119, species="daisy"):
    """A FlowerSystem.classify() result, shaped exactly like open_set.decide."""
    scores = [("daisy", 0.91), ("dandelion", 0.04), ("rose", 0.03),
              ("sunflower", 0.01), ("tulip", 0.01)]
    return {
        "gate_score": gate_score,
        "gate_threshold": GATE_T,
        "unknown_score": None if decision == osr.NON_FLOWER else unknown_score,
        "unknown_threshold": ENTROPY_T,
        "species": species if decision == osr.SUPPORTED else None,
        "class_scores": scores,
        "decision": decision,
    }


def make_ready(pipeline):
    """Run the real warm-up and record it, so the pipeline can serve."""
    pipeline.state.warmed = pipeline.warm_up()
    return pipeline
