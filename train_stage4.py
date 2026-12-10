"""Stage 4 training infrastructure (manifest r2): six-class specialist and its
matched five-class control. Supersedes train_specialist6.py (which reads the
r1 manifest and must not be used).

Variants
  specialist6  daisy, dandelion, rose, sunflower, tulip, other
               fit: known_train + other_train   early stopping: known_val + other_val
  control5     daisy, dandelion, rose, sunflower, tulip (order of classes.json)
               fit: known_train                 early stopping: known_val
Both use exactly the same known images, seeds 42/43/44 and the five-class
baseline recipe (train_mobilenet.py + train_mobilenet_finetune.py): frozen
ImageNet MobileNetV2 + head (Adam 1e-3, <= 30 epochs), then fine-tuning from
block_14_expand with BatchNorm frozen (Adam 1e-5, <= 20 epochs), early stopping
on validation loss (patience 5, best weights restored), 128x128 input, the
baseline augmentation layers seeded per run, balanced class weights computed
from each variant's own training counts.

Only the four roles above can be read. Test roles, unknown_* roles, the
permanent diagnostic set, the variant B pool and the hard-negative species are
refused. Variant B (training on the variant B pool) is deliberately not
implemented: it may only be added if variant A fails the predeclared
source-bias check (see open_set_data/stage4/STAGE4_PROTOCOL.md).

Outputs (one folder per variant and seed; refuses to run if any requested
folder exists): open_set_data/stage4/runs_r2/<variant>/seed_<seed>/

    python train_stage4.py --dry-run [--write-report]
    python train_stage4.py --variant specialist6 --seed 42
    python train_stage4.py --variant control5            # all three seeds
"""
import argparse
import csv
import datetime
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
STAGE4_DIR = BASE_DIR / "open_set_data" / "stage4"
MANIFEST = STAGE4_DIR / "stage4_manifest_r2.csv"
MANIFEST_META = STAGE4_DIR / "stage4_manifest_r2.json"
DIAG_SPLIT = STAGE4_DIR / "diagnostic_split_r2.csv"
R1_MANIFEST = STAGE4_DIR / "stage4_manifest.csv"
ELIG = BASE_DIR / "open_set_data" / "eligibility" / "v6" / "eligibility_v6.csv"
CLASSES_JSON = BASE_DIR / "classes.json"
RUNS_DIR = STAGE4_DIR / "runs_r2"
DRYRUN_REPORT = STAGE4_DIR / "dryrun_r2_report.json"
SEEDS = (42, 43, 44)
CAP = 100

KNOWN5 = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
VARIANTS = {
    "specialist6": {"class_names": KNOWN5 + ["other"], "fit": ("known_train", "other_train"),
                    "early_stop": ("known_val", "other_val")},
    "control5": {"class_names": KNOWN5, "fit": ("known_train",), "early_stop": ("known_val",)},
}
READABLE_ROLES = ("known_train", "other_train", "known_val", "other_val")
NEVER_READ = ("known_test", "other_test", "unknown_val", "unknown_test", "diagnostic_permanent",
              "variant_b_pool", "hard_negative_reserved", "other_cap_excess",
              "excluded_near_duplicate_rule", "excluded_unverified_label")
SPECIES_ROLES = ("other_train", "other_val", "other_test", "hard_negative_reserved", "unknown_val", "unknown_test")
DIFFERENCES = [
    "Output layer: 6 units (specialist6) vs 5 units (control5); all other layers identical.",
    "Training data: specialist6 additionally fits on 1,947 other_train images (28 species).",
    ("Early stopping: specialist6 monitors loss on known_val + other_val (1,257 images); control5 on known_val "
    "only (646 images). control5 has no 'other' class to validate."),
    "Class weights: balanced over 6 classes vs 5 classes, from each variant's own training counts.",
    "Steps per epoch differ because the training sets differ in size (4,929 vs 2,982 images).",
    ("Versus the original five-class baseline (flower_mobilenet_finetuned.keras): known_train has 2,982 images "
    "(eligibility v6) instead of 3,021, the baseline used no class weights, a single seed (42) and augmentation "
    "seeded 42 in every layer. control5 is the matched comparison; the original baseline is reference only."),
    "TensorFlow is not fully deterministic, so a repeated seed may not reproduce a run bit for bit.",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------- manifest

def load_manifest(verify_images=True):
    for p in (MANIFEST, MANIFEST_META, DIAG_SPLIT, R1_MANIFEST, ELIG, CLASSES_JSON):
        if not p.is_file():
            raise SystemExit(f"Required file missing: {p.relative_to(BASE_DIR)}")
    meta = json.loads(MANIFEST_META.read_text())
    if meta.get("revision") != "r2":
        raise SystemExit("expected manifest revision r2")
    for p in (MANIFEST, DIAG_SPLIT):
        if sha256(p) != meta["outputs_sha256"][p.name]:
            raise SystemExit(f"{p.name} does not match stage4_manifest_r2.json")
    if sha256(R1_MANIFEST) != meta["derived_from"][R1_MANIFEST.name]:
        raise SystemExit("r1 manifest changed since r2 was derived")
    if sha256(ELIG) != meta["inputs_sha256"][ELIG.name]:
        raise SystemExit("eligibility_v6.csv changed since r2 was built")
    if not all(meta["checks"].values()):
        raise SystemExit("stage4_manifest_r2.json records failed checks")
    if json.loads(CLASSES_JSON.read_text()) != KNOWN5:
        raise SystemExit("classes.json order differs from the five-class mapping used here")
    rows = list(csv.DictReader(MANIFEST.open(newline="")))

    species = defaultdict(set)
    for r in rows:
        if r["species_name"] and r["stage4_role"] in SPECIES_ROLES:
            species[r["stage4_role"]].add(r["species_name"])
    for i, a in enumerate(SPECIES_ROLES):
        for b in SPECIES_ROLES[i + 1:]:
            if species[a] & species[b]:
                raise SystemExit(f"species shared by {a} and {b}")
    per_species = Counter((r["stage4_role"], r["species_name"]) for r in rows
                          if r["stage4_role"] in ("other_train", "other_val", "other_test"))
    if max(per_species.values()) > CAP:
        raise SystemExit("an 'other' species exceeds the cap")
    if len({r["image_path"] for r in rows}) != len(rows):
        raise SystemExit("duplicate image paths in the manifest")
    if verify_images:
        bad = [r["image_path"] for r in rows if r["stage4_role"] in READABLE_ROLES
               and sha256(BASE_DIR / r["image_path"]) != r["sha256"]]
        if bad:
            raise SystemExit(f"{len(bad)} images do not match their checksum, e.g. {bad[:3]}")
    return meta, rows


def select(rows, variant, part):
    """Paths and labels for one variant ('fit' or 'early_stop'), with the
    variant's own label mapping."""
    cfg = VARIANTS[variant]
    roles = cfg[part]
    if not set(roles) <= set(READABLE_ROLES) or set(roles) & set(NEVER_READ):
        raise SystemExit(f"role set {roles} is not allowed")
    names = cfg["class_names"]
    sel = [r for r in rows if r["stage4_role"] in roles]
    labels = []
    for r in sel:
        if r["class_name"] not in names:
            raise SystemExit(f"{r['image_path']}: class {r['class_name']!r} not in {variant}")
        labels.append(names.index(r["class_name"]))
    return (np.array([str(BASE_DIR / r["image_path"]) for r in sel]), np.array(labels, dtype=np.int32), sel)


def class_weights(labels, n_classes):
    counts = np.bincount(labels, minlength=n_classes)
    return {c: float(len(labels) / (n_classes * counts[c])) for c in range(n_classes)}


# --------------------------------------------------------------- pipeline

def build_augmentation(seed):
    """train.build_augmentation() with every layer seeded from `seed`."""
    import tensorflow as tf
    return tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal", seed=seed),
        tf.keras.layers.RandomRotation(0.1, seed=seed),
        tf.keras.layers.RandomZoom(0.15, seed=seed),
        tf.keras.layers.RandomTranslation(0.1, 0.1, seed=seed),
        tf.keras.layers.RandomContrast(0.15, seed=seed),
    ], name="data_augmentation")


def augmentation_matches_baseline():
    import train

    def strip(model):
        return [(type(layer).__name__, {k: v for k, v in layer.get_config().items() if k not in ("seed", "name")})
                for layer in model.layers]
    return strip(build_augmentation(0)) == strip(train.build_augmentation())


def make_dataset(paths, labels, seed=None, augmentation=None):
    """flower_data.make_dataset with a seeded shuffle for training data."""
    import tensorflow as tf

    from flower_data import BATCH_SIZE, load_image
    ds = tf.data.Dataset.from_tensor_slices((paths, labels)).map(load_image, num_parallel_calls=tf.data.AUTOTUNE)
    if augmentation is not None:
        ds = ds.shuffle(len(paths), seed=seed)
    ds = ds.batch(BATCH_SIZE)
    if augmentation is not None:
        ds = ds.map(lambda x, y: (augmentation(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


def run_dir(variant, seed):
    return RUNS_DIR / variant / f"seed_{seed}"


# --------------------------------------------------------------- training

def train_one(variant, seed, rows):
    import tensorflow as tf

    import train_mobilenet as p1
    import train_mobilenet_finetune as p2

    names = VARIANTS[variant]["class_names"]
    out = run_dir(variant, seed)
    out.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(seed)
    tr_p, tr_y, _ = select(rows, variant, "fit")
    va_p, va_y, _ = select(rows, variant, "early_stop")
    cw = class_weights(tr_y, len(names))
    train_ds = make_dataset(tr_p, tr_y, seed=seed, augmentation=build_augmentation(seed))
    val_ds = make_dataset(va_p, va_y)

    def stopper(patience):
        return [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]

    model = p1.build_model(len(names))
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=p1.LEARNING_RATE),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=p1.EPOCHS, class_weight=cw,
                   callbacks=stopper(p1.EARLY_STOPPING_PATIENCE))
    model.save(out / f"{variant}_phase1.keras")
    p2.unfreeze_top_layers(model)
    p2.compile_model(model, p2.LEARNING_RATE)
    h2 = model.fit(train_ds, validation_data=val_ds, epochs=p2.EPOCHS, class_weight=cw,
                   callbacks=stopper(p2.EARLY_STOPPING_PATIENCE))
    model.save(out / f"{variant}.keras")

    pred = model.predict(val_ds, verbose=0).argmax(axis=1)
    (out / "classes.json").write_text(json.dumps(names, indent=2))
    (out / "history.json").write_text(json.dumps({"phase1": h1.history, "phase2": h2.history}, indent=2))
    (out / "early_stop_metrics.json").write_text(json.dumps({
        "note": "early-stopping validation set; not a test result",
        "accuracy": float((pred == va_y).mean()),
        "confusion": [[int(((va_y == t) & (pred == p)).sum()) for p in range(len(names))] for t in range(len(names))]},
        indent=2))
    (out / "run_config.json").write_text(json.dumps({
        "variant": variant, "seed": seed, "class_names": names, "class_weights": cw,
        "fit_roles": VARIANTS[variant]["fit"], "early_stop_roles": VARIANTS[variant]["early_stop"],
        "phase1": {"lr": p1.LEARNING_RATE, "max_epochs": p1.EPOCHS, "patience": p1.EARLY_STOPPING_PATIENCE,
                   "epochs_run": len(h1.history["loss"])},
        "phase2": {"lr": p2.LEARNING_RATE, "max_epochs": p2.EPOCHS, "patience": p2.EARLY_STOPPING_PATIENCE,
                   "fine_tune_from": p2.FINE_TUNE_FROM, "epochs_run": len(h2.history["loss"])},
        "manifest_sha256": sha256(MANIFEST), "script_sha256": sha256(__file__), "tensorflow": tf.__version__,
        "finished": datetime.datetime.now().isoformat(timespec="seconds")}, indent=2))
    print(f"{variant} seed {seed}: saved to {out.relative_to(BASE_DIR)}")


# ---------------------------------------------------------------- dry run

def ids(sel):
    return {(r["image_path"], r["sha256"]) for r in sel}


def dry_run(rows, meta, write_report):
    import tensorflow as tf

    import train_mobilenet as p1
    import train_mobilenet_finetune as p2
    from flower_data import IMG_SIZE, load_image

    sets = {v: {part: select(rows, v, part) for part in ("fit", "early_stop")} for v in VARIANTS}
    known = lambda sel: [r for r in sel if r["stage4_role"].startswith("known_")]
    six, five = sets["specialist6"], sets["control5"]
    forbidden_sha = {r["sha256"] for r in rows if r["stage4_role"] in NEVER_READ}
    forbidden_path = {r["image_path"] for r in rows if r["stage4_role"] in NEVER_READ}
    diag = list(csv.DictReader(DIAG_SPLIT.open(newline="")))
    diag_perm = {(d["image_path"], d["sha256"]) for d in diag if d["assignment"] == "diagnostic_permanent"}
    pool = {(d["image_path"], d["sha256"]) for d in diag if d["assignment"] == "variant_b_pool"}
    everything_read = [r for v in sets.values() for part in v.values() for r in part[2]]

    def label_of(variant, r):
        return VARIANTS[variant]["class_names"].index(r["class_name"])
    checks = {
        "known_fit_ids_identical": ids(known(six["fit"][2])) == ids(five["fit"][2]),
        "known_early_stop_ids_identical": ids(known(six["early_stop"][2])) == ids(five["early_stop"][2]),
        "control5_reads_only_known_images": all(r["stage4_role"].startswith("known_") for p in five.values() for r in p[2]),
        "no_test_or_unknown_role_read": not any(r["stage4_role"] in NEVER_READ for r in everything_read),
        "no_forbidden_image_by_path_or_sha": not any(r["image_path"] in forbidden_path or r["sha256"] in forbidden_sha
                                                     for r in everything_read),
        "permanent_diagnostic_never_read": not (ids(everything_read) & diag_perm) and len(diag_perm) == 186,
        "variant_b_pool_never_read": not (ids(everything_read) & pool) and len(pool) == 187,
        "fit_and_early_stop_disjoint": all(not (ids(v["fit"][2]) & ids(v["early_stop"][2])) for v in sets.values())
        and all(not ({r["sha256"] for r in v["fit"][2]} & {r["sha256"] for r in v["early_stop"][2]})
                for v in sets.values()),
        "control5_classes_equal_classes_json": VARIANTS["control5"]["class_names"] == json.loads(CLASSES_JSON.read_text()),
        "specialist6_first_five_equal_control5_and_last_is_other":
            VARIANTS["specialist6"]["class_names"][:5] == VARIANTS["control5"]["class_names"]
            and VARIANTS["specialist6"]["class_names"][5] == "other",
        "known_labels_identical_across_variants": all(
            label_of("specialist6", r) == label_of("control5", r) == int(r["label"])
            for r in known(six["fit"][2]) + known(six["early_stop"][2])),
        "other_label_is_5": all(int(r["label"]) == 5 for p in six.values() for r in p[2] if r["class_name"] == "other"),
        "all_three_seeds_planned": set(SEEDS) == {42, 43, 44},
        "all_output_dirs_free": all(not run_dir(v, s).exists() for v in VARIANTS for s in SEEDS),
        "augmentation_matches_baseline_except_seed": augmentation_matches_baseline(),
    }
    decoded, bad = 0, []
    for p in sorted({r["image_path"] for r in everything_read}):
        try:
            img, _ = load_image(tf.constant(str(BASE_DIR / p)), 0)
            ok = tuple(img.shape) == (*IMG_SIZE, 3) and bool(np.isfinite(img.numpy()).all())
            decoded += ok
            if not ok:
                bad.append(p)
        except Exception as error:   # noqa: BLE001 - report any decode failure
            bad.append(f"{p}: {error}")
    checks["all_read_images_decode"] = not bad
    shapes, unfreeze = {}, {}
    for v, cfg in VARIANTS.items():
        model = p1.build_model(len(cfg["class_names"]))
        shapes[v] = list(model.output_shape)
        _, start, trainable = p2.unfreeze_top_layers(model)
        unfreeze[v] = {"layer": p2.FINE_TUNE_FROM, "index": start, "trainable_layers": len(trainable)}
    checks["output_shapes_6_and_5"] = shapes == {"specialist6": [None, 6], "control5": [None, 5]}
    checks["same_fine_tuning_layers"] = unfreeze["specialist6"] == unfreeze["control5"]

    def counts(variant, part):
        _, y, _ = sets[variant][part]
        names = VARIANTS[variant]["class_names"]
        return {names[c]: int((y == c).sum()) for c in range(len(names))} | {"total": len(y)}
    report = {
        "manifest": {MANIFEST.name: sha256(MANIFEST), DIAG_SPLIT.name: sha256(DIAG_SPLIT)},
        "seeds": list(SEEDS),
        "planned_runs": [str(run_dir(v, s).relative_to(BASE_DIR)) for v in VARIANTS for s in SEEDS],
        "counts": {v: {part: counts(v, part) for part in ("fit", "early_stop")} for v in VARIANTS},
        "class_weights": {v: {VARIANTS[v]["class_names"][c]: round(w, 4)
                              for c, w in class_weights(sets[v]["fit"][1], len(VARIANTS[v]["class_names"])).items()}
                          for v in VARIANTS},
        "roles_read": {v: {part: sorted({r["stage4_role"] for r in sets[v][part][2]}) for part in sets[v]}
                       for v in VARIANTS},
        "images_decoded": decoded,
        "model_output_shapes": shapes, "fine_tuning": unfreeze,
        "recipe": {"phase1": {"lr": p1.LEARNING_RATE, "max_epochs": p1.EPOCHS, "patience": p1.EARLY_STOPPING_PATIENCE},
                   "phase2": {"lr": p2.LEARNING_RATE, "max_epochs": p2.EPOCHS, "patience": p2.EARLY_STOPPING_PATIENCE}},
        "documented_differences": DIFFERENCES,
        "checks": checks,
        "trained": False,
    }
    print(json.dumps(report, indent=1))
    if not all(checks.values()):
        raise SystemExit(f"dry run FAILED: {[k for k, v in checks.items() if not v]}")
    if write_report:
        if DRYRUN_REPORT.exists():
            raise SystemExit(f"{DRYRUN_REPORT.name} already exists - refusing to overwrite")
        report["script_sha256"] = sha256(__file__)
        DRYRUN_REPORT.write_text(json.dumps(report, indent=2))
        print(f"wrote {DRYRUN_REPORT.relative_to(BASE_DIR)}")
    print("dry run OK - nothing trained")


def main():
    ap = argparse.ArgumentParser(description="Stage 4 training (six-class specialist and five-class control).")
    ap.add_argument("--variant", choices=sorted(VARIANTS))
    ap.add_argument("--seed", type=int, action="append", choices=SEEDS, help="repeatable; default: all three")
    ap.add_argument("--dry-run", action="store_true", help="verify data, mappings and recipe; train nothing")
    ap.add_argument("--write-report", action="store_true", help="with --dry-run: save dryrun_r2_report.json")
    args = ap.parse_args()
    meta, rows = load_manifest(verify_images=True)
    if args.dry_run:
        dry_run(rows, meta, args.write_report)
        return
    if not args.variant:
        raise SystemExit("--variant is required for training")
    seeds = tuple(args.seed or SEEDS)
    taken = [s for s in seeds if run_dir(args.variant, s).exists()]
    if taken:
        raise SystemExit(f"run folders already exist for {args.variant} seeds {taken} - refusing to overwrite")
    for s in seeds:
        train_one(args.variant, s, rows)


if __name__ == "__main__":
    main()
