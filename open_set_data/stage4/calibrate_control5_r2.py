"""Stage 4 operating-threshold calibration for the control5 runs (seeds 42, 43, 44).

Protocol (STAGE4_PROTOCOL.md, section 4): each variant is calibrated to 5%
known-flower false rejection on known_val; the control5 score is the entropy
of its softmax output (the Stage 3 method). One threshold per seed; the
protocol defines no aggregation across seeds.

Method (as Stage 3 and calibrate_specialist6_r2.py): threshold =
open_set.threshold_for_frr(entropy on known_val, 0.05); an image is rejected as
unknown when entropy > threshold (open_set.is_unknown).

Data: known_val only (646 images), checksum-verified. Run before any test
data is read. Writes calibration_control5_r2.json; refuses to overwrite.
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

OUT = HERE / "calibration_control5_r2.json"
TARGET_FRR = 0.05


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
    _, rows = t.load_manifest(verify_images=False)
    paths, labels, sel = t.select(rows, "control5", "early_stop")
    if sorted({r["stage4_role"] for r in sel}) != ["known_val"] or len(sel) != 646:
        raise SystemExit("unexpected data")
    if any(sha256(BASE / r["image_path"]) != r["sha256"] for r in sel):
        raise SystemExit("known_val checksum mismatch")
    names = t.VARIANTS["control5"]["class_names"]
    report = {
        "protocol": "STAGE4_PROTOCOL.md section 4 / stage4_protocol_r2.json",
        "variant": "control5", "score": "entropy of softmax (nats)", "target_known_frr": TARGET_FRR,
        "threshold_rule": "open_set.threshold_for_frr(entropy on known_val, 0.05); reject as unknown if entropy > threshold",
        "data": {"role": "known_val", "n": len(sel),
                 "image_ids_sha256": hashlib.sha256("\n".join(f"{r['image_path']} {r['sha256']}" for r in sel).encode()).hexdigest()},
        "seed_aggregation": "none (the protocol defines none); one threshold per seed",
        "seeds": {},
    }
    for seed in t.SEEDS:
        model_path = t.run_dir("control5", seed) / "control5.keras"
        prob = tf.keras.models.load_model(model_path, compile=False).predict(t.make_dataset(paths, labels), verbose=0)
        ent = osr.confidence_scores(prob)["entropy"]
        thr = osr.threshold_for_frr(ent, TARGET_FRR)
        rej = osr.is_unknown(ent, thr)
        pred = prob.argmax(axis=1)
        acc = ~rej
        report["seeds"][str(seed)] = {
            "model": str(model_path.relative_to(BASE)), "model_sha256": sha256(model_path), "threshold": thr,
            "known_val_false_rejection": {"k": int(rej.sum()), "n": len(sel), "rate_ci95": wilson(int(rej.sum()), len(sel))},
            "known_val_acceptance_rate_pct": round(100 * acc.mean(), 2),
            "accepted_species_accuracy_ci95": wilson(int((pred[acc] == labels[acc]).sum()), int(acc.sum())),
            "per_class_false_rejected": {names[i]: [int(rej[labels == i].sum()), int((labels == i).sum())] for i in range(5)},
        }
    report["inputs_sha256"] = {t.MANIFEST.name: sha256(t.MANIFEST), "open_set.py": sha256(BASE / "open_set.py"),
                               "train_stage4.py": sha256(BASE / "train_stage4.py"), Path(__file__).name: sha256(__file__)}
    report["created"] = datetime.datetime.now().isoformat(timespec="seconds")
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({s: {k: v[k] for k in ("threshold", "known_val_false_rejection", "accepted_species_accuracy_ci95")}
                      for s, v in report["seeds"].items()}, indent=1))


if __name__ == "__main__":
    main()
