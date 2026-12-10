"""Binary flower gate (flower vs not-flower) trained from eligibility v6.

Positives: gate_role == positive (Kaggle flowers + eligible Oxford flowers).
Negatives: gate_role == negative (Caltech-256 images screened for flowers by
machine-assisted visual review, not human-verified, apart from the 300-image
human spot-check sample). In the frozen manifests these images carry the
screening codes ai_visual_screening_c3 / _c4 / _list_b_pass2_provisional.
Everything else (held out, pending, excluded, over cap) is ignored.

Model: ImageNet MobileNetV2 (frozen) + sigmoid head, 128x128, same preprocessing
as the existing models (raw 0-255 input, Rescaling inside the model).
Threshold: chosen on validation for a target flower false-rejection rate.
Test: reported once - FAR / FRR overall and by subgroup, Wilson 95% CIs.

Usage:
    python3 train_gate.py --dry-run          # check data only, no training
    python3 train_gate.py                    # train, calibrate, evaluate
Outputs: flower_gate.keras, gate_threshold.json, gate_report.json,
training_history_gate.png (existing files are never overwritten).
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
ELIG_VERSION = "v6"
ELIG = BASE_DIR / "open_set_data/eligibility/v6/eligibility_v6.csv"
ELIG_AUDIT = BASE_DIR / "open_set_data/eligibility/v6/audit_v6.json"
NEG = BASE_DIR / "open_set_data/negatives/caltech256/final_r3/negatives_final_r3.csv"
NEG_VERIFICATION = BASE_DIR / "open_set_data/negatives/caltech256/final_r3/verification_final_r3.json"
POS_STATS = BASE_DIR / "open_set_data/negatives/caltech256/c2/positive_image_stats_c2.csv"
OUT_MODEL = BASE_DIR / "flower_gate.keras"
OUT_THRESH = BASE_DIR / "gate_threshold.json"
OUT_REPORT = BASE_DIR / "gate_report.json"
OUT_PLOT = BASE_DIR / "training_history_gate.png"
IMG_SIZE = (128, 128)
SEED, BATCH = 42, 32
ILLUSTRATION = {"032.cartman", "104.homer-simpson", "205.superman", "236.unicorn", "144.minotaur", "020.brain-101",
                "163.playing-card", "184.sheet-music", "002.american-flag"}


def read(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def wilson(k, n, z=1.96):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(100 * p, 2), round(100 * max(0, c - h), 2), round(100 * min(1, c + h), 2)]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_inputs():
    """Refuse to run unless eligibility v6 and the negatives manifest are the
    exact, verified files recorded in their audits."""
    for path in (ELIG, ELIG_AUDIT, NEG, NEG_VERIFICATION):
        if not path.is_file():
            raise SystemExit(f"Required file missing: {path.relative_to(BASE_DIR)}")
    audit = json.loads(ELIG_AUDIT.read_text())
    if audit.get("eligibility_version") != ELIG_VERSION:
        raise SystemExit(f"{ELIG_AUDIT.name} describes {audit.get('eligibility_version')!r}, expected {ELIG_VERSION!r}")
    if sha256(ELIG) != audit["outputs_sha256"][ELIG.name]:
        raise SystemExit(f"{ELIG.name} does not match the checksum in {ELIG_AUDIT.name}")
    if not all(audit["checks"].values()):
        raise SystemExit(f"{ELIG_AUDIT.name} records failed checks: "
                         f"{[k for k, v in audit['checks'].items() if not v]}")
    verification = json.loads(NEG_VERIFICATION.read_text())
    if sha256(NEG) != verification["outputs_sha256"][NEG.name]:
        raise SystemExit(f"{NEG.name} does not match the checksum in {NEG_VERIFICATION.name}")
    if not all(verification["checks"].values()):
        raise SystemExit(f"{NEG_VERIFICATION.name} records failed checks")
    if audit["based_on"].get(NEG.name) != sha256(NEG):
        raise SystemExit(f"{ELIG.name} was not built from this {NEG.name}")


def load_rows():
    validate_inputs()
    neg_info = {r["image_path"]: r for r in read(NEG)}
    pos_info = {r["image_path"]: r for r in read(POS_STATS)}
    rows = []
    for r in read(ELIG):
        if r["gate_role"] not in ("positive", "negative"):
            continue
        y = 1 if r["gate_role"] == "positive" else 0
        tags = []
        if y == 0:
            n = neg_info[r["image_path"]]
            tags += ["grayscale"] * (n["grayscale"] == "yes") + ["plain_background"] * (n["plain_background"] == "yes")
            tags += ["illustration"] * (n["category"] in ILLUSTRATION) + ["car_side_stress"] * (n["stress_test_group"] != "")
            group = n["category"]
        else:
            s = pos_info[r["image_path"]]
            tags += ["grayscale"] * (s["colour_class"] == "grayscale") + ["plain_background"] * (float(s["top_colour_share"]) >= 0.5)
            tags += [r["source"]]
            group = r["class_label"] or r["species_name"]
        rows.append({"path": str(BASE_DIR / r["image_path"]), "y": y, "split": r["split"], "tags": tags, "group": group})
    eligible_negatives = {r["path"] for r in rows if r["y"] == 0}
    if eligible_negatives != {str(BASE_DIR / p) for p in neg_info}:
        raise SystemExit(f"Negatives in {ELIG.name} and {NEG.name} differ")
    return rows


def main():
    ap = argparse.ArgumentParser(description="Train the binary flower gate from eligibility v6.")
    ap.add_argument("--dry-run", action="store_true", help="verify data and print counts; no training")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--target-frr", type=float, default=0.05, help="flower false-rejection rate on validation")
    args = ap.parse_args()

    rows = load_rows()
    counts = Counter((r["split"], r["y"]) for r in rows)
    print("split  positives  negatives")
    for s in ("train", "val", "test"):
        print(f"{s:5s}  {counts[(s, 1)]:9d}  {counts[(s, 0)]:9d}")
    missing = [r["path"] for r in rows if not Path(r["path"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} image files missing, e.g. {missing[:3]}")
    if args.dry_run:
        import tensorflow as tf
        sample = [r for r in rows if r["split"] == "train"][:64]
        for r in sample:
            img = tf.io.decode_image(tf.io.read_file(r["path"]), channels=3, expand_animations=False)
            assert img.shape[-1] == 3
        print(f"dry run OK: {len(rows)} labelled images, all files present, {len(sample)} decoded")
        return
    for p in (OUT_MODEL, OUT_THRESH, OUT_REPORT, OUT_PLOT):
        if p.exists():
            raise SystemExit(f"{p.name} already exists - refusing to overwrite")

    import tensorflow as tf
    from train import build_augmentation
    tf.keras.utils.set_random_seed(SEED)

    def ds(split, training=False):
        rs = [r for r in rows if r["split"] == split]
        paths = np.array([r["path"] for r in rs])
        ys = np.array([r["y"] for r in rs], dtype=np.float32)

        def load(p, y):
            img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
            img.set_shape([None, None, 3])
            return tf.image.resize(img, IMG_SIZE), y
        d = tf.data.Dataset.from_tensor_slices((paths, ys)).map(load, num_parallel_calls=tf.data.AUTOTUNE)
        if training:
            aug = build_augmentation()
            d = d.shuffle(len(rs), seed=SEED).batch(BATCH).map(lambda x, y: (aug(x, training=True), y),
                                                                 num_parallel_calls=tf.data.AUTOTUNE)
        else:
            d = d.batch(BATCH)
        return d.prefetch(tf.data.AUTOTUNE), rs

    train_ds, train_rows = ds("train", True)
    val_ds, val_rows = ds("val")
    test_ds, test_rows = ds("test")
    npos, nneg = counts[("train", 1)], counts[("train", 0)]
    class_weight = {0: (npos + nneg) / (2 * nneg), 1: (npos + nneg) / (2 * npos)}

    base = tf.keras.applications.MobileNetV2(input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = tf.keras.Input(shape=(*IMG_SIZE, 3))
    x = tf.keras.layers.Rescaling(1.0 / 127.5, offset=-1.0)(inp)
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    out = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inp, out, name="flower_gate_mobilenetv2")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", tf.keras.metrics.AUC(name="auc")])
    hist = model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, class_weight=class_weight,
                     callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)])
    model.save(OUT_MODEL)

    val_p = model.predict(val_ds, verbose=0).ravel()
    val_y = np.array([r["y"] for r in val_rows])
    thr = float(np.quantile(val_p[val_y == 1], args.target_frr))   # accept flowers with score >= thr
    OUT_THRESH.write_text(json.dumps({"threshold": thr, "target_frr": args.target_frr, "chosen_on": "validation"}, indent=2))

    def report(prob, rs):
        y = np.array([r["y"] for r in rs])
        acc = prob >= thr
        out = {"n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
               "FRR": wilson(int(((~acc) & (y == 1)).sum()), int(y.sum())),
               "FAR": wilson(int((acc & (y == 0)).sum()), int((1 - y).sum())), "subgroups": {}}
        tags = sorted({t for r in rs for t in r["tags"]})
        for t in tags:
            idx = np.array([t in r["tags"] for r in rs])
            for cls, name in ((0, "FAR"), (1, "FRR")):
                m = idx & (y == cls)
                n = int(m.sum())
                if n == 0:
                    continue
                k = int((acc[m] if cls == 0 else ~acc[m]).sum())
                out["subgroups"][f"{t}|{name}"] = {"n": n, "rate_ci95": wilson(k, n), "small_sample": n < 30}
        return out

    test_p = model.predict(test_ds, verbose=0).ravel()
    rep = {"threshold": thr, "val": report(val_p, val_rows), "test": report(test_p, test_rows),
           "note": "Rates in percent: [estimate, lower 95%, upper 95%] (Wilson). Test evaluated once."}
    OUT_REPORT.write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep["test"], indent=1))

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 4))
    for i, k in enumerate(("accuracy", "loss")):
        plt.subplot(1, 2, i + 1)
        plt.plot(hist.history[k], label="Training")
        plt.plot(hist.history[f"val_{k}"], label="Validation")
        plt.title(f"Gate {k}"); plt.xlabel("Epoch"); plt.legend()
    plt.tight_layout(); plt.savefig(OUT_PLOT, dpi=150)


if __name__ == "__main__":
    main()
