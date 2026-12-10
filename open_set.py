"""Stage 3: three-way decision - non-flower, unknown flower or supported species.

Pipeline for one image (same preprocessing as predict.py and training):

1. The binary gate (flower_gate.keras) scores "is this a flower?". A score
   below the gate threshold (gate_threshold.json) -> "non_flower".
2. The five-class specialist (flower_mobilenet_finetuned.keras) gives class
   probabilities and a 1280-d embedding (its global-average-pooling layer).
3. An unknown-flower score is computed from these. A score above the
   calibrated threshold -> "unknown_flower"; otherwise the specialist's top
   class is returned.

Unknown scores (higher = more likely unknown):
    msp          1 - max softmax probability
    margin       1 - (top probability - second probability)
    entropy      entropy of the softmax distribution (nats)
    mahalanobis  smallest squared Mahalanobis distance to the five class
                 means (shared covariance, Ledoit-Wolf shrinkage)
    knn          1 - cosine similarity to the k-th nearest training embedding

The rejector parameters and thresholds are produced by calibrate_open_set.py
from known-class training data and validation data only.
"""
import json
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
STAGE3_DIR = BASE_DIR / "open_set_data" / "stage3"
GATE_MODEL = BASE_DIR / "flower_gate.keras"
GATE_THRESHOLD = BASE_DIR / "gate_threshold.json"
SPECIALIST_MODEL = BASE_DIR / "flower_mobilenet_finetuned.keras"
REJECTOR_PARAMS = STAGE3_DIR / "open_set_rejector.npz"
REJECTOR_CONFIG = STAGE3_DIR / "open_set_config.json"

CONFIDENCE_METHODS = ("msp", "margin", "entropy")
EMBEDDING_METHODS = ("mahalanobis", "knn")
METHODS = CONFIDENCE_METHODS + EMBEDDING_METHODS
KNN_K = 10

NON_FLOWER, UNKNOWN_FLOWER, SUPPORTED = "non_flower", "unknown_flower", "supported_flower"


class OpenSetLoadError(Exception):
    """A model, threshold or rejector file is missing or inconsistent."""


# ------------------------------------------------------------------ scoring

def l2_normalise(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


class Rejector:
    """Class representations fitted on known-class training embeddings."""

    def __init__(self, means, precision, bank, k=KNN_K):
        self.means = np.asarray(means, dtype=np.float64)          # (C, D)
        self.precision = np.asarray(precision, dtype=np.float64)  # (D, D)
        self.bank = l2_normalise(bank)                            # (N, D)
        self.k = int(k)

    @classmethod
    def fit(cls, embeddings, labels, k=KNN_K):
        """Class means, a shared (tied) covariance with Ledoit-Wolf shrinkage,
        and the normalised training embeddings for nearest-neighbour search."""
        from sklearn.covariance import LedoitWolf
        embeddings = np.asarray(embeddings, dtype=np.float64)
        labels = np.asarray(labels)
        classes = np.unique(labels)
        if not np.array_equal(classes, np.arange(len(classes))):
            raise ValueError("labels must be 0..C-1 with every class present")
        means = np.stack([embeddings[labels == c].mean(axis=0) for c in classes])
        centred = embeddings - means[labels]
        precision = LedoitWolf(assume_centered=True).fit(centred).precision_
        if len(embeddings) < k:
            raise ValueError(f"need at least k={k} training embeddings")
        return cls(means, precision, embeddings, k)

    def save(self, path):
        np.savez_compressed(path, means=self.means, precision=self.precision,
                            bank=self.bank, k=self.k)

    @classmethod
    def load(cls, path):
        with np.load(path) as data:
            return cls(data["means"], data["precision"], data["bank"], int(data["k"]))

    def mahalanobis(self, embeddings):
        x = np.asarray(embeddings, dtype=np.float64)
        dist = np.stack([((x - m) @ self.precision * (x - m)).sum(axis=1) for m in self.means], axis=1)
        return dist.min(axis=1)

    def knn(self, embeddings):
        sims = l2_normalise(embeddings) @ self.bank.T              # (N, bank)
        kth = -np.partition(-sims, self.k - 1, axis=1)[:, self.k - 1]
        return 1.0 - kth


def confidence_scores(probabilities):
    p = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-12, 1.0)
    top2 = -np.sort(-p, axis=1)[:, :2]
    return {"msp": 1.0 - top2[:, 0],
            "margin": 1.0 - (top2[:, 0] - top2[:, 1]),
            "entropy": -(p * np.log(p)).sum(axis=1)}


def unknown_scores(probabilities, embeddings, rejector, methods=METHODS):
    out = {}
    if any(m in CONFIDENCE_METHODS for m in methods):
        conf = confidence_scores(probabilities)
        out.update({m: conf[m] for m in methods if m in conf})
    if "mahalanobis" in methods:
        out["mahalanobis"] = rejector.mahalanobis(embeddings)
    if "knn" in methods:
        out["knn"] = rejector.knn(embeddings)
    return out


def threshold_for_frr(known_scores, target_frr):
    """Threshold such that a fraction target_frr of known scores lie above it.
    An image is rejected as unknown when its score is strictly greater."""
    return float(np.quantile(np.asarray(known_scores, dtype=np.float64), 1.0 - target_frr))


def is_unknown(score, threshold):
    return np.asarray(score) > threshold


# ----------------------------------------------------------------- pipeline

def embedding_model(specialist):
    """Model returning (embedding, probabilities) from the specialist."""
    import tensorflow as tf
    pools = [l for l in specialist.layers if isinstance(l, tf.keras.layers.GlobalAveragePooling2D)]
    if len(pools) != 1:
        raise OpenSetLoadError("specialist must contain exactly one GlobalAveragePooling2D layer")
    return tf.keras.Model(specialist.inputs, [pools[0].output, specialist.outputs[0]])


def decide(gate_score, gate_threshold, probabilities, unknown_score, unknown_threshold, class_names):
    """Combine gate and specialist outputs for one image into a decision."""
    probabilities = np.asarray(probabilities, dtype=np.float64)
    ranked = sorted(zip(class_names, probabilities.tolist()), key=lambda t: t[1], reverse=True)
    result = {"gate_score": float(gate_score), "gate_threshold": float(gate_threshold),
              "unknown_score": None, "unknown_threshold": float(unknown_threshold),
              "species": None, "class_scores": ranked}
    if gate_score < gate_threshold:          # same rule as train_gate.py: accept if score >= threshold
        result["decision"] = NON_FLOWER
        return result
    result["unknown_score"] = float(unknown_score)
    if is_unknown(unknown_score, unknown_threshold):
        result["decision"] = UNKNOWN_FLOWER
    else:
        result["decision"] = SUPPORTED
        result["species"] = ranked[0][0]
    return result


class FlowerSystem:
    """Gate + specialist + unknown-flower rejector."""

    def __init__(self, gate, gate_threshold, specialist, class_names, rejector, method, unknown_threshold):
        if method not in METHODS:
            raise OpenSetLoadError(f"unknown rejection method {method!r}")
        self.gate = gate
        self.gate_threshold = float(gate_threshold)
        self.embedder = embedding_model(specialist)
        self.class_names = list(class_names)
        self.rejector = rejector
        self.method = method
        self.unknown_threshold = float(unknown_threshold)

    def scores(self, batch):
        """Gate scores, probabilities, embeddings and unknown scores for a batch."""
        gate = self.gate.predict(batch, verbose=0).ravel()
        emb, prob = self.embedder.predict(batch, verbose=0)
        unk = unknown_scores(prob, emb, self.rejector, (self.method,))[self.method]
        return gate, prob, emb, unk

    def classify(self, batch):
        gate, prob, _, unk = self.scores(batch)
        return [decide(g, self.gate_threshold, p, u, self.unknown_threshold, self.class_names)
                for g, p, u in zip(gate, prob, unk)]


def read_json(path):
    with Path(path).open(encoding="utf-8") as f:
        return json.load(f)


def load_system(gate_path=GATE_MODEL, gate_threshold_path=GATE_THRESHOLD,
                specialist_path=SPECIALIST_MODEL, params_path=REJECTOR_PARAMS,
                config_path=REJECTOR_CONFIG, method=None):
    """Load every component. `method` overrides the selected method.

    The rejector parameters (class means, covariance, kNN bank) are needed
    only by the embedding methods; the confidence methods use the specialist's
    probabilities and the threshold in the config file.
    """
    import tensorflow as tf

    from predict import ModelLoadError, load_model_and_classes

    for p in (gate_path, gate_threshold_path, config_path):
        if not Path(p).is_file():
            raise OpenSetLoadError(f"Required file not found: {Path(p).name}")
    try:
        specialist, class_names = load_model_and_classes(specialist_path)
    except ModelLoadError as error:
        raise OpenSetLoadError(str(error)) from error
    try:
        gate = tf.keras.models.load_model(gate_path)
    except Exception as error:
        raise OpenSetLoadError(f"Could not load {Path(gate_path).name}: {error}") from error
    if tuple(gate.output_shape[1:]) != (1,):
        raise OpenSetLoadError(f"{Path(gate_path).name} must have a single sigmoid output")
    gate_threshold = read_json(gate_threshold_path)["threshold"]
    config = read_json(config_path)
    if config.get("class_names") != class_names:
        raise OpenSetLoadError("open_set_config.json was calibrated for different classes")
    method = method or config["selected_method"]
    if method not in config["thresholds"]:
        raise OpenSetLoadError(f"no calibrated threshold for method {method!r}")
    rejector = None
    if method in EMBEDDING_METHODS:
        if not Path(params_path).is_file():
            raise OpenSetLoadError(f"Required file not found: {Path(params_path).name} "
                                   f"(needed for the {method} method)")
        rejector = Rejector.load(params_path)
    return FlowerSystem(gate, gate_threshold, specialist, class_names, rejector,
                        method, config["thresholds"][method])
