# Open-set data

This folder holds the frozen manifests, protocols and results for the flower gate, Stage 3 and Stage 4. Manifests list image paths, SHA-256 checksums and labels only. **No images are included.**

## Images you need to supply

Scripts look for images at these paths, relative to the repository root. They verify every image against the SHA-256 recorded in the manifests.

| Dataset | Where to put it | Source |
|---|---|---|
| Kaggle Flowers Recognition | `data/flowers/{daisy,dandelion,rose,sunflower,tulip}/` | https://www.kaggle.com/datasets/alxmamaev/flowers-recognition (see `data/flowers/README.txt`) |
| Oxford 102 Category Flower Dataset | `open_set_data/oxford_102/jpg/image_00001.jpg` … `image_08189.jpg` (the `jpg/` folder from `102flowers.tgz`) | https://www.robots.ox.ac.uk/~vgg/data/flowers/102/ |
| Caltech-256 | `open_set_data/negatives/caltech256/raw/256_ObjectCategories/<category>/<image>.jpg` | https://data.caltech.edu/records/nyy15-4j048 (DOI 10.22002/D1.20087) |

A file with a different checksum (for example, a re-encoded copy) is refused.

## What is here

| Path | Contents |
|---|---|
| `eligibility/v6/eligibility_v6.csv`, `audit_v6.json` | Role of every image (gate positive or negative, the five classes, the Oxford role, test or validation split) and the audit with its checks and checksums. Used by `train_gate.py`, Stage 3 and Stage 4 |
| `negatives/caltech256/final_r3/negatives_final_r3.csv`, `verification_final_r3.json` | Caltech-256 non-flower images used by the gate, with screening tags and checks |
| `negatives/caltech256/c2/positive_image_stats_c2.csv` | Colour statistics of the flower images (greyscale and plain-background tags for the gate's subgroup report) |
| `manifests/duplicate_pairs.csv` | Near-duplicate candidate pairs (perceptual hash and feature similarity). Used to build the Stage 4 manifests |
| `stage3/` | Stage 3 report, selected method and thresholds, validation and test results |
| `stage4/` | Stage 4 protocol, manifests (r1 and r2), calibration, evaluation results and report |

## About the AI-screening codes

The Caltech-256 non-flower images were checked for flowers before use. In the frozen manifests (`eligibility_v6.csv`, `audit_v6.json`, `negatives_final_r3.csv` and `verification_final_r3.json`), this check appears in two forms:
- **screening codes:** `ai_visual_screening_c3`, `ai_visual_screening_c4` and `ai_visual_screening_list_b_pass2_provisional`;
- **descriptions:** phrases such as "AI-screened Caltech-256 negative".

**What these codes mean:** Machine-assisted visual review, not human-verified.

They describe how images were screened. **They do not mean that a person checked every image.** Only a random sample of 300 screened images was checked by a person (seed 20261207, stratified by screening list and split). It found 0 flowers; the 95% upper bound on the error rate is about 1.6%, population-weighted and conservative.

**Why the codes are kept:** the four manifests are released byte for byte unchanged. Their SHA-256 checksums are verified by `train_gate.py` and recorded in the Stage 3 and Stage 4 files, so rewording them would break the reproducibility chain.
