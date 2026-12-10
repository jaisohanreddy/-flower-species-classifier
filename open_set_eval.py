"""Shared data loading and metrics for calibrate_open_set.py and
evaluate_open_set.py (Stage 3, unknown-flower rejection)."""
import csv
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

import open_set as osr

BASE_DIR = osr.BASE_DIR
ELIGIBILITY = BASE_DIR / "open_set_data" / "eligibility" / "v6" / "eligibility_v6.csv"
NON_FLOWER_LABEL = "non_flower"
UNKNOWN_LABEL = "unknown_flower"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    """[estimate, lower, upper] in percent (Wilson 95% interval)."""
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 2), round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def load_items(split_roles, class_names, gate_negative_split=None):
    """Rows of eligibility v6 for the requested specialist roles.

    split_roles: e.g. ("known_val", "unknown_val"). Known rows get label
    0..4 from class_names; unknown rows get label -1 and their species name.
    If gate_negative_split is given, gate negatives of that split are added
    with label -2 (non-flower), for end-to-end evaluation.
    """
    import train_gate
    train_gate.validate_inputs()       # eligibility v6 / negatives r3 checksums
    index = {n: i for i, n in enumerate(class_names)}
    items = []
    with ELIGIBILITY.open(newline="") as f:
        for r in csv.DictReader(f):
            role = r["specialist_role"]
            if role in split_roles:
                if role.startswith("known"):
                    items.append({"path": str(BASE_DIR / r["image_path"]), "label": index[r["class_label"]],
                                  "group": r["class_label"], "role": role})
                else:
                    items.append({"path": str(BASE_DIR / r["image_path"]), "label": -1,
                                  "group": r["species_name"], "role": role})
            elif gate_negative_split and r["gate_role"] == "negative" and r["split"] == gate_negative_split:
                items.append({"path": str(BASE_DIR / r["image_path"]), "label": -2,
                              "group": r["negative_category"] or "caltech256", "role": "gate_negative"})
    roles = Counter(i["role"] for i in items)
    for role in split_roles:
        if roles[role] == 0:
            raise SystemExit(f"no images with specialist_role={role!r} in {ELIGIBILITY.name}")
    return items


def run_models(items, gate, embedder):
    """Gate scores, specialist embeddings and probabilities, in item order."""
    import tensorflow as tf

    from flower_data import make_dataset
    paths = np.array([i["path"] for i in items])
    ds = make_dataset(paths, np.zeros(len(paths), dtype=np.int32))   # no augmentation, order kept
    images = ds.map(lambda x, y: x)
    if gate is None:
        emb, prob = embedder.predict(images, verbose=0)
        g = None
    else:   # one decode per image for both models
        inp = tf.keras.Input(shape=embedder.input_shape[1:])
        emb_out, prob_out = embedder(inp)
        both = tf.keras.Model(inp, [emb_out, prob_out, gate(inp)])
        emb, prob, g = both.predict(images, verbose=0)
        g = g.ravel()
    assert len(emb) == len(items)
    return g, emb, prob


def method_metrics(score_known, score_unknown, threshold, known_items, unknown_items, known_pred):
    """Rejection metrics for one method at one threshold."""
    rej_k = osr.is_unknown(score_known, threshold)
    rej_u = osr.is_unknown(score_unknown, threshold)
    y = np.r_[np.zeros(len(score_known)), np.ones(len(score_unknown))]
    s = np.r_[score_known, score_unknown]
    out = {
        "threshold": float(threshold),
        "known_false_rejection": {"k": int(rej_k.sum()), "n": len(rej_k), "rate_ci95": wilson(int(rej_k.sum()), len(rej_k))},
        "unknown_rejection": {"k": int(rej_u.sum()), "n": len(rej_u), "rate_ci95": wilson(int(rej_u.sum()), len(rej_u))},
        "auroc_unknown_vs_known": round(float(roc_auc_score(y, s)), 4),
        "auprc_unknown_positive": round(float(average_precision_score(y, s)), 4),
        "auprc_unknown_positive_base_rate": round(float(y.mean()), 4),
        "per_known_class": {}, "per_unknown_species": {},
    }
    labels = np.array([i["label"] for i in known_items])
    for c in sorted({i["group"] for i in known_items}):
        m = np.array([i["group"] == c for i in known_items])
        acc = m & ~rej_k
        correct = int((known_pred[acc] == labels[acc]).sum())
        out["per_known_class"][c] = {
            "n": int(m.sum()), "falsely_rejected": int(rej_k[m].sum()),
            "false_rejection_ci95": wilson(int(rej_k[m].sum()), int(m.sum())),
            "accepted": int(acc.sum()), "accepted_correct_species": correct,
            "accepted_accuracy_ci95": wilson(correct, int(acc.sum())),
        }
    groups = defaultdict(list)
    for j, i in enumerate(unknown_items):
        groups[i["group"]].append(j)
    for sp, ix in sorted(groups.items()):
        k = int(rej_u[ix].sum())
        out["per_unknown_species"][sp] = {"n": len(ix), "rejected": k, "rate_ci95": wilson(k, len(ix))}
    accepted = ~rej_k
    out["known_accepted_species_accuracy"] = wilson(int((known_pred[accepted] == labels[accepted]).sum()), int(accepted.sum()))
    return out


def end_to_end(items, gate_scores, gate_threshold, probs, unknown, unknown_threshold, class_names):
    """Three-way decisions and a confusion matrix with raw counts."""
    truth_names = list(class_names) + [UNKNOWN_LABEL, NON_FLOWER_LABEL]
    pred_names = list(class_names) + [UNKNOWN_LABEL, NON_FLOWER_LABEL]
    cm = {t: {p: 0 for p in pred_names} for t in truth_names}
    for i, g, p, u in zip(items, gate_scores, probs, unknown):
        d = osr.decide(g, gate_threshold, p, u, unknown_threshold, class_names)
        pred = d["species"] if d["decision"] == osr.SUPPORTED else (
            UNKNOWN_LABEL if d["decision"] == osr.UNKNOWN_FLOWER else NON_FLOWER_LABEL)
        truth = class_names[i["label"]] if i["label"] >= 0 else (UNKNOWN_LABEL if i["label"] == -1 else NON_FLOWER_LABEL)
        cm[truth][pred] += 1
    known_n = sum(sum(cm[c].values()) for c in class_names)
    known_correct = sum(cm[c][c] for c in class_names)
    known_wrong_species = sum(cm[c][o] for c in class_names for o in class_names if o != c)
    known_rejected = sum(cm[c][UNKNOWN_LABEL] + cm[c][NON_FLOWER_LABEL] for c in class_names)
    unk_n = sum(cm[UNKNOWN_LABEL].values())
    unk_as_species = sum(cm[UNKNOWN_LABEL][c] for c in class_names)
    nf_n = sum(cm[NON_FLOWER_LABEL].values())
    nf_as_species = sum(cm[NON_FLOWER_LABEL][c] for c in class_names)
    return {
        "confusion_matrix_rows_truth_cols_prediction": cm,
        "supported_flowers": {"n": known_n, "correct_species": wilson(known_correct, known_n),
                              "wrong_species": wilson(known_wrong_species, known_n),
                              "rejected_total": wilson(known_rejected, known_n),
                              "rejected_by_gate": wilson(sum(cm[c][NON_FLOWER_LABEL] for c in class_names), known_n),
                              "rejected_as_unknown": wilson(sum(cm[c][UNKNOWN_LABEL] for c in class_names), known_n)},
        "unknown_flowers": {"n": unk_n, "labelled_unknown": wilson(cm[UNKNOWN_LABEL][UNKNOWN_LABEL], unk_n),
                            "labelled_non_flower": wilson(cm[UNKNOWN_LABEL][NON_FLOWER_LABEL], unk_n),
                            "given_a_supported_species": wilson(unk_as_species, unk_n)},
        "non_flowers": {"n": nf_n, "labelled_non_flower": wilson(cm[NON_FLOWER_LABEL][NON_FLOWER_LABEL], nf_n),
                        "labelled_unknown_flower": wilson(cm[NON_FLOWER_LABEL][UNKNOWN_LABEL], nf_n),
                        "given_a_supported_species": wilson(nf_as_species, nf_n)},
        "note": "Rates in percent: [estimate, lower 95%, upper 95%] (Wilson).",
    }
