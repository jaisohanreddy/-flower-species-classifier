"""Stage 3 final evaluation on the untouched test split (run once).

Reads the frozen calibration (open_set_data/stage3/open_set_config.json and
open_set_rejector.npz), checks every input against the checksums recorded at
calibration, and evaluates on:
    known_test     Kaggle test images (five supported species)
    unknown_test   Oxford test species (never used for anything else)
    gate test negatives (Caltech-256), for the end-to-end three-way result
Nothing is tuned here: thresholds and the selected method come from the
calibration file. Writes open_set_data/stage3/test_report.json and refuses
to overwrite it.
"""
import json

import numpy as np
import tensorflow as tf

import open_set as osr
import open_set_eval as ev
from predict import load_model_and_classes

TEST_REPORT = osr.STAGE3_DIR / "test_report.json"


def main():
    if TEST_REPORT.exists():
        raise SystemExit(f"{TEST_REPORT.name} already exists - the test set is evaluated once")
    config = osr.read_json(osr.REJECTOR_CONFIG)
    for p in (osr.SPECIALIST_MODEL, osr.GATE_MODEL, osr.GATE_THRESHOLD, ev.ELIGIBILITY):
        if ev.sha256(p) != config["inputs_sha256"][p.name]:
            raise SystemExit(f"{p.name} changed since calibration")
    if ev.sha256(osr.REJECTOR_PARAMS) != config["rejector_sha256"]:
        raise SystemExit("open_set_rejector.npz changed since calibration")
    validation = osr.read_json(osr.STAGE3_DIR / "validation_report.json")

    specialist, class_names = load_model_and_classes(osr.SPECIALIST_MODEL)
    embedder = osr.embedding_model(specialist)
    gate = tf.keras.models.load_model(osr.GATE_MODEL)
    gate_threshold = osr.read_json(osr.GATE_THRESHOLD)["threshold"]
    rejector = osr.Rejector.load(osr.REJECTOR_PARAMS)

    test = ev.load_items(("known_test", "unknown_test"), class_names, gate_negative_split="test")
    test_species = {i["group"] for i in test if i["label"] == -1}
    overlap = test_species & set(config["calibrated_on"]["unknown_val_species"])
    if overlap:
        raise SystemExit(f"test species also used in calibration: {sorted(overlap)}")
    gate_t, emb_t, prob_t = ev.run_models(test, gate, embedder)

    lab = np.array([i["label"] for i in test])
    k, u = lab >= 0, lab == -1
    known_items = [i for i in test if i["label"] >= 0]
    unknown_items = [i for i in test if i["label"] == -1]
    scores = osr.unknown_scores(prob_t, emb_t, rejector)
    pred = prob_t.argmax(axis=1)
    th = config["thresholds"]
    sel = validation["selection"]
    report = {
        "selected_method_from_validation": config["selected_method"],
        "thresholds_from_validation": th,
        "counts": {"known_test": int(k.sum()), "unknown_test": int(u.sum()),
                   "unknown_test_species": len(test_species), "non_flower_test": int((lab == -2).sum())},
        "methods": {m: ev.method_metrics(scores[m][k], scores[m][u], th[m], known_items, unknown_items, pred[k])
                    for m in osr.METHODS},
        "specialist_test_accuracy_all_known": ev.wilson(int((pred[k] == lab[k]).sum()), int(k.sum())),
        "end_to_end_test": {m: ev.end_to_end(test, gate_t, gate_threshold, prob_t, scores[m], th[m], class_names)
                            for m in dict.fromkeys((config["selected_method"], sel["best_confidence_method"],
                                                    sel["best_embedding_method"]))},
        "note": "Single evaluation with thresholds and method frozen on validation. "
                "Rates in percent: [estimate, lower 95%, upper 95%] (Wilson).",
    }
    TEST_REPORT.write_text(json.dumps(report, indent=2))
    summary = {m: {"known_FRR": report["methods"][m]["known_false_rejection"]["rate_ci95"],
                   "unknown_rejection": report["methods"][m]["unknown_rejection"]["rate_ci95"],
                   "auroc": report["methods"][m]["auroc_unknown_vs_known"]} for m in osr.METHODS}
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
