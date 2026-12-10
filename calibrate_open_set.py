"""Stage 3 calibration: fit the unknown-flower rejector and choose a method.

Uses only:
    known_train   Kaggle training images (class means, covariance, kNN bank)
    known_val     Kaggle validation images (thresholds, method choice)
    unknown_val   Oxford validation species (method choice)
    gate validation negatives (end-to-end validation summary only)
Test images (known_test, unknown_test, gate test negatives) are never read.

Rule fixed before any result was seen:
    each method's threshold gives `--target-frr` (default 5%) false rejection
    of known validation flowers. The method with the highest validation
    unknown-rejection rate is selected; if the best two are within 1
    percentage point, the simpler one (confidence before embedding,
    then the order of open_set.METHODS) is selected.

Writes (refuses to overwrite) into open_set_data/stage3/:
    open_set_rejector.npz      class means, shared precision, kNN bank
    open_set_config.json       thresholds, selected method, input checksums
    validation_report.json     comparison of all methods on validation
"""
import argparse
import datetime
import json

import numpy as np
import tensorflow as tf

import open_set as osr
import open_set_eval as ev
from predict import load_model_and_classes

SEED = 42
TIE_MARGIN_PP = 1.0
VALIDATION_REPORT = osr.STAGE3_DIR / "validation_report.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--target-frr", type=float, default=0.05,
                    help="known-flower false rejection on validation (default 0.05)")
    args = ap.parse_args()
    outputs = (osr.REJECTOR_PARAMS, osr.REJECTOR_CONFIG, VALIDATION_REPORT)
    for p in outputs:
        if p.exists():
            raise SystemExit(f"{p.name} already exists - refusing to overwrite")
    tf.keras.utils.set_random_seed(SEED)

    specialist, class_names = load_model_and_classes(osr.SPECIALIST_MODEL)
    embedder = osr.embedding_model(specialist)
    gate = tf.keras.models.load_model(osr.GATE_MODEL)
    gate_threshold = osr.read_json(osr.GATE_THRESHOLD)["threshold"]

    train = ev.load_items(("known_train",), class_names)
    val = ev.load_items(("known_val", "unknown_val"), class_names, gate_negative_split="val")
    assert not any(i["role"].endswith("test") for i in train + val)
    print(f"known_train {len(train)}  known_val {sum(i['label'] >= 0 for i in val)}  "
          f"unknown_val {sum(i['label'] == -1 for i in val)}  val non-flowers {sum(i['label'] == -2 for i in val)}")

    _, emb_tr, _ = ev.run_models(train, None, embedder)
    y_tr = np.array([i["label"] for i in train])
    rejector = osr.Rejector.fit(emb_tr, y_tr)
    gate_v, emb_v, prob_v = ev.run_models(val, gate, embedder)

    lab = np.array([i["label"] for i in val])
    k, u = lab >= 0, lab == -1
    known_items = [i for i in val if i["label"] >= 0]
    unknown_items = [i for i in val if i["label"] == -1]
    scores = osr.unknown_scores(prob_v, emb_v, rejector)
    pred = prob_v.argmax(axis=1)

    report = {"target_known_frr": args.target_frr, "methods": {}}
    thresholds = {}
    for m in osr.METHODS:
        thresholds[m] = osr.threshold_for_frr(scores[m][k], args.target_frr)
        report["methods"][m] = ev.method_metrics(scores[m][k], scores[m][u], thresholds[m],
                                                 known_items, unknown_items, pred[k])
    rates = {m: report["methods"][m]["unknown_rejection"]["rate_ci95"][0] for m in osr.METHODS}
    ranked = sorted(osr.METHODS, key=lambda m: -rates[m])
    close = [m for m in ranked if rates[ranked[0]] - rates[m] < TIE_MARGIN_PP]
    selected = min(close, key=osr.METHODS.index)
    report["selection"] = {
        "rule": f"highest validation unknown rejection at {args.target_frr:.0%} known FRR; "
                f"within {TIE_MARGIN_PP} pp prefer the simpler method (order {list(osr.METHODS)})",
        "unknown_rejection_by_method_pct": rates, "selected": selected,
        "best_confidence_method": max(osr.CONFIDENCE_METHODS, key=lambda m: rates[m]),
        "best_embedding_method": max(osr.EMBEDDING_METHODS, key=lambda m: rates[m]),
    }
    report["specialist_val_accuracy_all_known"] = ev.wilson(int((pred[k] == lab[k]).sum()), int(k.sum()))
    report["end_to_end_validation"] = {
        m: ev.end_to_end(val, gate_v, gate_threshold, prob_v, scores[m], thresholds[m], class_names)
        for m in (selected, report["selection"]["best_confidence_method"], report["selection"]["best_embedding_method"])
    }
    report["note"] = ("Validation figures are optimistic: thresholds and the method were chosen on these "
                      "images, and the specialist used known_val for early stopping.")

    osr.STAGE3_DIR.mkdir(parents=True, exist_ok=True)
    rejector.save(osr.REJECTOR_PARAMS)
    config = {
        "selected_method": selected, "thresholds": thresholds, "target_known_frr": args.target_frr,
        "reject_if": "unknown score > threshold (after the gate accepts: gate score >= gate threshold)",
        "knn_k": osr.KNN_K, "class_names": class_names,
        "fitted_on": {"known_train": len(train)},
        "calibrated_on": {"known_val": int(k.sum()), "unknown_val": int(u.sum()),
                          "unknown_val_species": sorted({i["group"] for i in unknown_items})},
        "inputs_sha256": {p.name: ev.sha256(p) for p in (osr.SPECIALIST_MODEL, osr.GATE_MODEL,
                                                          osr.GATE_THRESHOLD, ev.ELIGIBILITY)},
        "rejector_sha256": ev.sha256(osr.REJECTOR_PARAMS),
        "created": datetime.date.today().isoformat(),
    }
    osr.REJECTOR_CONFIG.write_text(json.dumps(config, indent=2))
    VALIDATION_REPORT.write_text(json.dumps(report, indent=2))
    print(json.dumps({"unknown_rejection_pct": rates, "selected": selected,
                      "auroc": {m: report["methods"][m]["auroc_unknown_vs_known"] for m in osr.METHODS}}, indent=1))


if __name__ == "__main__":
    main()
