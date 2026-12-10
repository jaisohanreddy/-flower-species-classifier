"""Stage 4 source-bias check (no model is used or trained).

All known-class training images are Kaggle web photos and all "other" images
are Oxford 102 photos. This script measures how strongly simple acquisition
cues separate the two sources, using image statistics only:

  groups   kaggle_known_train   Kaggle, five supported species (known_train)
           oxford_other_train   Oxford, other_train species
           oxford_same_species  Oxford images of rose / sunflower / oxeye daisy /
                                common dandelion (source_diagnostic): same species as
                                Kaggle, so any separation here is source, not species
  cues     stored width, height, shorter side, aspect ratio, JPEG bytes per pixel,
           sharpness of the 128x128 model input (variance of the Laplacian)
  measure  AUROC of each cue alone for "Oxford vs Kaggle" (0.5 = no signal;
           values near 0 or 1 = the cue alone identifies the source)

It also simulates one candidate mitigation, "resolution matching": each Oxford
image is downscaled so its longer side is 320 px (a typical Kaggle size) and
re-saved as JPEG (quality 75) before the usual decode and 128x128 resize.

Writes source_bias_report.json in this folder and refuses to overwrite it.
"""
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
sys.path.insert(0, str(BASE))
OUT = HERE / "source_bias_report.json"
MATCH_LONG_SIDE, MATCH_JPEG_QUALITY = 320, 75


def sharpness(img128):
    g = 0.299 * img128[..., 0] + 0.587 * img128[..., 1] + 0.114 * img128[..., 2]
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return float(lap.var())


def model_input(data):
    import tensorflow as tf

    from flower_data import IMG_SIZE
    img = tf.io.decode_image(data, channels=3, expand_animations=False)
    return tf.image.resize(img, IMG_SIZE).numpy()


def stats(path, simulate_matching=False):
    data = Path(path).read_bytes()
    with Image.open(io.BytesIO(data)) as im:
        w, h = im.size
        if simulate_matching:
            scale = MATCH_LONG_SIDE / max(w, h)
            if scale < 1:
                im = im.convert("RGB").resize((round(w * scale), round(h * scale)), Image.LANCZOS)
                buf = io.BytesIO()
                im.save(buf, format="JPEG", quality=MATCH_JPEG_QUALITY)
                data = buf.getvalue()
                w, h = im.size
    return {"width": w, "height": h, "short_side": min(w, h), "aspect_ratio": max(w, h) / min(w, h),
            "bytes_per_pixel": len(data) / (w * h), "sharpness_128": sharpness(model_input(data))}


def auroc(kaggle, oxford, key):
    y = np.r_[np.zeros(len(kaggle)), np.ones(len(oxford))]
    x = np.r_[[s[key] for s in kaggle], [s[key] for s in oxford]]
    return round(float(roc_auc_score(y, x)), 3)


def summary(group, key):
    v = np.array([s[key] for s in group])
    return [round(float(q), 3) for q in np.quantile(v, [0.05, 0.5, 0.95])]


def main():
    if OUT.exists():
        raise SystemExit(f"{OUT.name} already exists - refusing to overwrite")
    rows = list(csv.DictReader((HERE / "stage4_manifest.csv").open(newline="")))
    paths = {g: [BASE / r["image_path"] for r in rows if r["stage4_role"] == role]
             for g, role in (("kaggle_known_train", "known_train"), ("oxford_other_train", "other_train"),
                             ("oxford_same_species", "source_diagnostic"))}
    kaggle_same = {"daisy", "dandelion", "rose", "sunflower"}       # no Oxford tulips exist
    paths["kaggle_same_species"] = [BASE / r["image_path"] for r in rows
                                    if r["stage4_role"] == "known_train" and r["class_name"] in kaggle_same]
    s = {g: [stats(p) for p in ps] for g, ps in paths.items()}
    s_matched = {g: [stats(p, simulate_matching=True) for p in paths[g]]
                 for g in ("oxford_other_train", "oxford_same_species")}
    keys = ["width", "height", "short_side", "aspect_ratio", "bytes_per_pixel", "sharpness_128"]
    report = {
        "counts": {g: len(v) for g, v in s.items()},
        "quantiles_5_50_95": {g: {k: summary(v, k) for k in keys} for g, v in s.items()},
        "auroc_oxford_vs_kaggle": {
            "other_train_vs_kaggle_known_train": {k: auroc(s["kaggle_known_train"], s["oxford_other_train"], k) for k in keys},
            "same_species_oxford_vs_kaggle": {k: auroc(s["kaggle_same_species"], s["oxford_same_species"], k) for k in keys},
        },
        "after_simulated_resolution_matching": {
            "settings": {"long_side": MATCH_LONG_SIDE, "jpeg_quality": MATCH_JPEG_QUALITY},
            "quantiles_5_50_95": {g: {k: summary(v, k) for k in keys} for g, v in s_matched.items()},
            "other_train_vs_kaggle_known_train": {k: auroc(s["kaggle_known_train"], s_matched["oxford_other_train"], k) for k in keys},
            "same_species_oxford_vs_kaggle": {k: auroc(s["kaggle_same_species"], s_matched["oxford_same_species"], k) for k in keys},
        },
        "kaggle_share_short_side_ge_500": round(float(np.mean([x["short_side"] >= 500 for x in s["kaggle_known_train"]])), 4),
        "oxford_other_share_short_side_ge_500": round(float(np.mean([x["short_side"] >= 500 for x in s["oxford_other_train"]])), 4),
        "note": "AUROC is for the cue alone; 0.5 means no separation. No model was used.",
    }
    OUT.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ("counts", "auroc_oxford_vs_kaggle", "kaggle_share_short_side_ge_500",
                                             "oxford_other_share_short_side_ge_500")}, indent=1))
    print(json.dumps({k: v for k, v in report["after_simulated_resolution_matching"].items()
                      if k != "quantiles_5_50_95"}, indent=1))


if __name__ == "__main__":
    main()
