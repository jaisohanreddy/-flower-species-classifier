"""Stage 4 operating-threshold calibration for the specialist6 runs (seeds 42, 43, 44).

Protocol (STAGE4_PROTOCOL.md, section 4): each variant is calibrated to 5%
known-flower false rejection on known_val; the specialist6 score is P(other);
its plain top-class decision is reported as well. Results are per seed; the
protocol defines no aggregation of thresholds across seeds, so none is made.

Method (same as Stage 3, open_set.threshold_for_frr / is_unknown):
    threshold = quantile of P(other) on known_val at 1 - 0.05 (linear interpolation)
    an image is rejected as unknown when P(other) > threshold
    otherwise it is given the most probable of the five known classes

Data: known_val only (646 Kaggle validation images), loaded through
train_stage4.select(); their checksums are verified before use. No other image
is opened. Writes calibration_specialist6_r2.json in this folder and refuses
to overwrite it. Nothing is trained and no model file is changed.
"""
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
import open_set as osr
import train_stage4 as t

OUT = HERE / "calibration_specialist6_r2.json"
TARGET_FRR = 0.05
OTHER = t.VARIANTS["specialist6"]["class_names"].index("other")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 2), round(100 * max(0.0, c - h), 2), round(100 * min(1.0, c + h), 2)]


def main():
    import tensorflow as tf
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists - refusing to overwrite")
    _meta, rows = t.load_manifest(verify_images=False)          # manifest metadata and checks only
    paths, labels, sel = t.select(rows, "specialist6", "early_stop")
    keep = [i for i, r in enumerate(sel) if r["stage4_role"] == "known_val"]
    paths, labels, sel = paths[keep], labels[keep], [sel[i] for i in keep]
    roles_loaded = sorted({r["stage4_role"] for r in sel})
    if roles_loaded != ["known_val"] or len(sel) != 646:
        raise SystemExit(f"unexpected data: {roles_loaded}, {len(sel)} images")
    bad = [r["image_path"] for r in sel if sha256(BASE / r["image_path"]) != r["sha256"]]
    if bad:
        raise SystemExit(f"{len(bad)} known_val images fail their checksum")
    names = t.VARIANTS["specialist6"]["class_names"]

    report = {
        "protocol": "STAGE4_PROTOCOL.md section 4 / stage4_protocol_r2.json",
        "variant": "specialist6", "score": "P(other)", "target_known_frr": TARGET_FRR,
        "threshold_rule": "np.quantile(P(other) on known_val, 1 - target, linear); reject as unknown if P(other) > threshold "
                          "(open_set.threshold_for_frr / is_unknown); accepted images get the top known class",
        "data": {"role": "known_val", "n": len(sel), "per_class": {c: int((labels == i).sum()) for i, c in enumerate(names[:5])},
                 "image_ids_sha256": hashlib.sha256("\n".join(f"{r['image_path']} {r['sha256']}" for r in sel).encode()).hexdigest()},
        "seed_aggregation": "none (the protocol defines none); one threshold per seed",
        "seeds": {},
    }
    for seed in t.SEEDS:
        model_path = t.run_dir("specialist6", seed) / "specialist6.keras"
        model = tf.keras.models.load_model(model_path, compile=False)
        prob = model.predict(t.make_dataset(paths, labels), verbose=0)
        p_other = prob[:, OTHER].astype(np.float64)
        thr = osr.threshold_for_frr(p_other, TARGET_FRR)
        rejected = osr.is_unknown(p_other, thr)
        known_pred = prob[:, :OTHER].argmax(axis=1)
        accepted = ~rejected
        argmax_other = prob.argmax(axis=1) == OTHER
        per_class = {}
        for i, c in enumerate(names[:OTHER]):
            m = labels == i
            per_class[c] = {"n": int(m.sum()), "false_rejected": int(rejected[m].sum()),
                            "false_rejection_ci95": wilson(int(rejected[m].sum()), int(m.sum())),
                            "accepted_correct_species": int((known_pred[m & accepted] == i).sum()),
                            "accepted": int((m & accepted).sum())}
        n_acc = int(accepted.sum())
        report["seeds"][str(seed)] = {
            "model": str(model_path.relative_to(BASE)), "model_sha256": sha256(model_path),
            "threshold": thr,
            "known_val_false_rejection": {"k": int(rejected.sum()), "n": len(sel),
                                          "rate_ci95": wilson(int(rejected.sum()), len(sel))},
            "known_val_acceptance_rate_pct": round(100 * n_acc / len(sel), 2),
            "accepted_species_accuracy_ci95": wilson(int((known_pred[accepted] == labels[accepted]).sum()), n_acc),
            "per_class": per_class,
            "p_other_quantiles_known_val": {q: float(np.quantile(p_other, q)) for q in (0.5, 0.9, 0.95, 0.99)},
            "top_class_decision_reference": {
                "rule": "unknown if argmax over six classes is 'other'",
                "known_val_false_rejection": {"k": int(argmax_other.sum()), "n": len(sel),
                                              "rate_ci95": wilson(int(argmax_other.sum()), len(sel))}},
        }
    report["inputs_sha256"] = {t.MANIFEST.name: sha256(t.MANIFEST), "train_stage4.py": sha256(BASE / "train_stage4.py"),
                               "open_set.py": sha256(BASE / "open_set.py"), Path(__file__).name: sha256(__file__)}
    report["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    report["note"] = ("Validation-only calibration. known_val was also used for early stopping, so these figures are "
                      "optimistic. No test, diagnostic, variant-B or unknown_* data was loaded.")
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({s: {k: v[k] for k in ("threshold", "known_val_false_rejection", "known_val_acceptance_rate_pct",
                                            "accepted_species_accuracy_ci95", "top_class_decision_reference")}
                      for s, v in report["seeds"].items()}, indent=1))


if __name__ == "__main__":
    main()
