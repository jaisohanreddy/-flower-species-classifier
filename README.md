# Flower Species Classifier

Image classification of five flower species (daisy, dandelion, rose, sunflower, tulip) with TensorFlow/Keras, extended into an open-set recogniser. For any image it answers **not a flower**, **unknown flower** (a species outside the five), or one of the **five supported species**.

The project has four parts:

| Part | What it does | Main result |
|---|---|---|
| 1. Five-class classifier | CNNs from scratch vs MobileNetV2 transfer learning | Fine-tuned MobileNetV2: test accuracy 0.861 (0.832–0.886) |
| 2. Flower gate | Binary flower / not-a-flower filter | Test: 4.78% of flowers rejected, 0.24% of non-flowers accepted (held-out Caltech-256 categories) |
| 3. Stage 3 | Unknown-flower rejection from the five-class model's confidence | Only 17.7% of unseen species rejected |
| 4. Stage 4 | Six-class model with an "other flower" class (outlier exposure), 3 seeds, matched control | 93.5–94.3% of fresh unseen species rejected (control: 18.5–22.9%) |

Full results, with confidence intervals for every stage, are in [`FINAL_PROJECT_REPORT.md`](FINAL_PROJECT_REPORT.md).

> **Read the limitations.** Some test sets were reused across stages (see [Which results are fresh](#which-results-are-fresh)). All Stage 4 "other" images come from one dataset (Oxford 102) and all supported-species images from another (Kaggle), so a dataset-source effect can't be fully ruled out. Near-duplicates also cross the original Kaggle split.

## Status

| Component | Status |
|---|---|
| CNN baseline, CNN + augmentation, MobileNetV2 frozen and fine-tuned (`train*.py`) | Completed, evaluated |
| Command-line prediction (`predict.py`) and the original local app (`path.py`) | Working (five-class classifier, no gate and no rejection) |
| Flower gate (`train_gate.py`) | Completed, evaluated |
| Stage 3 open-set system (`predict.py --open-set`) | Working; weak on unseen species |
| Stage 4 six-class model (`train_stage4.py`) | Completed and evaluated. **Not part of `predict.py`**, which still runs Stage 3 |
| Inference API (`api/`) and website demo (`web/`) | Working, **localhost only**. Three selectable configurations: Specialist6 (Stage 4) as the default, the fine-tuned MobileNetV2 (Stage 3), and the augmented CNN. Separate code from `predict.py` and `path.py`, which are unchanged |

**Trained model files (`*.keras`) are not distributed**; licensing checks are pending (see [Data, models and licences](#data-models-and-licences)). The training scripts recreate them.

## 1. Five-class classifier

**Data:** [Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition) (Kaggle, A. Mamaev), 4,317 web-collected JPEG photos:

| Class | Daisy | Dandelion | Rose | Sunflower | Tulip |
|---|---|---|---|---|---|
| Images | 764 | 1,052 | 784 | 733 | 984 |

The split is a stratified 70/15/15 with seed 42: 3,021 training, 648 validation and 648 test images, made by `flower_data.load_split`.

**Results** (648 test images, seed 42, Wilson 95% intervals):

| Model | Test accuracy (95% CI) | Test loss | Macro F1 | Source |
|---|---|---|---|---|
| Baseline CNN | 0.679 (0.642–0.714) | 0.893 | 0.672 | `results/classification_report_cnn_baseline.txt` |
| CNN + augmentation | 0.741 (0.706–0.773) | 0.738 | 0.738 | `results/classification_report_cnn_v2.txt` |
| MobileNetV2, frozen base | 0.844 (0.814–0.870) | 0.462 | 0.842 | `results/classification_report_mobilenet.txt` |
| MobileNetV2, fine-tuned | **0.861** (0.832–0.886) | 0.439 | 0.859 | `results/classification_report_mobilenet_finetuned.txt` |

- **Small fine-tuning gain:** the two MobileNetV2 intervals overlap, so fine-tuning adds only 1.7 points.
- **Where the CNN numbers come from:** they were measured after training by `evaluate_cnn.py`, which checks that it reproduces the exact 648-image test set (see `results/evaluation_cnn.json`).
- **Weakest class:** rose has the lowest F1 for every model.

**Architecture and training:**
- **Input:** 128×128 RGB, raw 0–255 pixels; each model scales its own input.
- **Preprocessing:** images are decoded with TensorFlow and resized bilinearly. `predict.py` also applies EXIF rotation.
- **Augmentation** (training only): horizontal flip, rotation ±36°, zoom ±15%, translation ±10%, contrast ±15%.

| Model | Architecture | Training |
|---|---|---|
| Baseline CNN | 3 × [Conv 3×3 (32/64/128) + ReLU + MaxPool] → Dense 128 → Dropout 0.3 → Dense 5 | Adam, ≤ 50 epochs, early stopping (patience 3), no augmentation |
| CNN + augmentation | Same | With augmentation; patience 8 |
| MobileNetV2, frozen | Rescaling to [−1, 1] → MobileNetV2 (ImageNet, frozen) → GAP → Dropout 0.2 → Dense 5 | Adam 1e-3, ≤ 30 epochs, patience 5 |
| MobileNetV2, fine-tuned | Frozen model, with layers from `block_14_expand` onward unfrozen (BatchNorm stays frozen) | Adam 1e-5, ≤ 20 epochs, patience 5 |

Every model keeps the weights from its lowest-validation-loss epoch.

## 2. Flower gate

`train_gate.py` trains a binary classifier: frozen MobileNetV2 plus a sigmoid output.
- **Flowers:** Kaggle training images and 57 Oxford 102 training species.
- **Non-flowers:** Caltech-256 images, with categories split between training, validation and test.
- **Threshold:** 0.8841 (`gate_threshold.json`), chosen on validation for 5% flower rejection.

| | Flowers wrongly rejected (FRR) | Non-flowers wrongly accepted (FAR) |
|---|---|---|
| Validation | 5.01% (4.19–5.99) | 1.25% (0.86–1.82) |
| Test | 4.78% (3.93–5.79), 97 / 2,030 | 0.24% (0.10–0.55), 5 / 2,109 |

**Caveats:**
- **FAR applies only to the held-out Caltech-256 categories.** It depends on which object categories are tested and is not a general rate.
- **Kaggle flowers are rejected more often** than Oxford flowers (8.5% vs 3.0%). An unblinded visual review, not human-verified, found that in about half of the rejected Kaggle images no flower is the main subject.
- **Non-flower labels:** Machine-assisted visual review, not human-verified. This describes the screening process; it does not mean that every image was checked by a person. A person checked a random sample of 300 and found no flowers (95% upper bound about 1.6%). The frozen manifests record this screening with the codes `ai_visual_screening_*` and the phrase "AI-screened"; they are kept unchanged so that their checksums still match (see `open_set_data/README.md`).

Full results by subgroup are in `gate_report.json`.

## 3. Stage 3: unknown-flower rejection from the five-class model

`predict.py --open-set` chains three steps:
1. **The gate:** a score below 0.8841 means "not a flower".
2. **The fine-tuned five-class model.**
3. **Entropy rejection:** entropy above 0.9291 means "unknown flower"; otherwise the top species is returned.

**How the method was chosen:**
- **Calibration** (`calibrate_open_set.py`): five scores were compared on validation (21 Oxford species), each calibrated to 5% known-flower rejection. The scores were max softmax, margin, entropy, Mahalanobis distance and kNN distance on the 1,280-d embedding.
- **Selection:** entropy rejected the most unknowns on validation (26.1%, AUROC 0.785). The embedding methods were close to chance.

**Test results** (`evaluate_open_set.py`, run once with everything frozen):

| Test images | Correct answer | Main error |
|---|---|---|
| Supported flowers (647 Kaggle) | 78.5% correct species | 14.4% rejected (8.5% by the gate, 5.9% as unknown); 7.1% wrong species |
| Unknown flowers (1,383 images, 20 Oxford species) | 17.1% "unknown flower" | **79.8% given a supported species** |
| Non-flowers (2,109, held-out Caltech-256 categories only) | 99.8% "not a flower" | 0.24% given a species |

**Conclusion:** a model trained on five classes alone confidently names most unseen species. Details are in `open_set_data/stage3/STAGE3_REPORT.md`.

## 4. Stage 4: "other flower" class (outlier exposure)

**Protocol** (`open_set_data/stage4/STAGE4_PROTOCOL.md`, frozen before training):
- **Models compared:** a six-class model (`specialist6`: the five species plus "other") against a matched five-class control (`control5`).
- **Same training recipe:** identical known-class images, seeds 42/43/44, the same recipe and fine-tuning layers.

**"Other" species:**
- **Training:** 28 Oxford species, capped at 100 images each (1,947 images).
- **Early stopping:** 9 species.
- **Fresh test:** 10 species (665 images).
- **Held back:** 9 look-alike species, for a later experiment.

**Thresholds:** each model was calibrated per seed to 5% known-flower rejection on validation. They are stored in `open_set_data/stage4/calibration_*_r2.json`.

**Fresh unknown species** (`other_test`, 665 images; classifier level, without the gate):

| Seed | control5 rejected | specialist6 rejected | Difference (95% CI, species bootstrap) |
|---|---|---|---|
| 42 | 19.4% | 93.7% | +74.3 pp (+68.8 to +78.5) |
| 43 | 18.5% | 93.5% | +75.0 pp (+70.0 to +80.8) |
| 44 | 22.9% | 94.3% | +71.4 pp (+65.4 to +77.7) |

**Supported flowers** (647 Kaggle test images, mean of seeds):
- **Closed-set accuracy:** 0.869 (specialist6) vs 0.864 (control5).
- **At the operating point:** 87.6% vs 90.1% species accuracy among accepted images.

**Source-bias check** (predeclared):
- **Method:** compares the six-class model on 186 untouched Oxford images of the supported species against the matching Kaggle test classes.
- **Result: passed.** +1.14 points in "other" rate (threshold 10) and +0.013 in mean P(other) (threshold 0.10). These are project thresholds, not established standards. Rose leans in the suspect direction (+5 to +8 points) but stays below the threshold.

**End to end with the gate** (on the Stage 3 unknown set, a *second use*):

| | Unknown flowers labelled unknown | Unknown flowers given a species |
|---|---|---|
| Stage 3 system | 17.1% | 79.8% |
| specialist6 | 71.2–73.5% | 23.4–25.8% |

Full results: `open_set_data/stage4/EVALUATION_STAGE4_R2.md` and `evaluation_r2_results.json`.

## Which results are fresh

| Test set | History | Status |
|---|---|---|
| Kaggle test split (648; 647 after exclusions) | Parts 1–4 | **Reused many times**; not an untouched test |
| Gate test set | Gate evaluation, then an image-by-image error analysis | Inspected; not untouched |
| Oxford `unknown_test` (20 species) | Stage 3 test, then reused in Stage 4 | **Previously used**; secondary evidence in Stage 4 |
| Oxford `other_test` (10 species) | First evaluated in Stage 4 | **Fresh** at the classifier level. The gate was trained on these species, so it gives no end-to-end evidence |
| Oxford supported-species diagnostic (186) | First evaluated in Stage 4 | **Fresh** |

## Repository layout

```text
.
├── README.md  FINAL_PROJECT_REPORT.md  RELEASE_AUDIT.md  LICENSE
├── requirements.txt  requirements-dev.txt
├── flower_data.py               dataset discovery, split and image pipeline (shared)
├── train.py                     CNN with augmentation
├── train_mobilenet.py           MobileNetV2, frozen base
├── train_mobilenet_finetune.py  MobileNetV2 fine-tuning
├── evaluate_cnn.py              evaluation-only script for the two CNNs
├── predict.py                   command-line prediction (closed set and --open-set)
├── path.py                      the original local Flask app (closed set; unchanged)
├── train_gate.py                flower gate (writes flower_gate.keras, gate_threshold.json, gate_report.json)
├── gate_threshold.json  gate_report.json
├── open_set.py                  open-set pipeline used by predict.py --open-set
├── open_set_eval.py             data roles and metrics for Stage 3
├── calibrate_open_set.py        Stage 3 calibration (validation data only)
├── evaluate_open_set.py         Stage 3 one-time test evaluation
├── train_stage4.py              Stage 4 training (specialist6 and control5)
├── classes.json
├── api/                         local inference API serving three configurations (see api/README.md)
├── web/                         the website, including the live demo (see web/README.md)
├── results/                     Part 1 metrics, reports and training curves
├── open_set_data/               frozen manifests, Stage 3 and Stage 4 protocols and results
│   └── README.md                which images to download, and where to put them
├── data/flowers/README.txt      where to put the Kaggle images
└── tests/                       unit tests (no dataset or trained model needed)
```

## Setup

Tested with **Python 3.14.0** and **TensorFlow 2.22.0rc0** (a pre-release) on macOS. Other versions are untested and may give slightly different numbers.

```bash
python3 -m venv .venv
source .venv/bin/activate                 # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt   # runtime + pytest + ruff
```

**Images:**
- **Kaggle images** go in `data/flowers/` (see `data/flowers/README.txt`); they're needed for every part.
- **Oxford 102 and Caltech-256** images are needed for parts 2–4; see `open_set_data/README.md` for where they go.
- **Checksums:** every image is checked against the SHA-256 recorded in the manifests.

## Usage

**Part 1: training, evaluation and prediction:**
```bash
python train.py                     # -> flower_model_v2.keras
python train_mobilenet.py           # -> flower_mobilenet.keras
python train_mobilenet_finetune.py  # -> flower_mobilenet_finetuned.keras
python evaluate_cnn.py              # needs flower_model.keras and flower_model_v2.keras
python predict.py path/to/flower.jpg --model finetuned
python path.py --port 5001          # the original five-class app at http://127.0.0.1:5001
```
- **`--model` options:** `original`, `v2`, `mobilenet`, `finetuned`, or a `.keras` file name.
- **Ports on macOS:** port 5000 may be taken by AirPlay, so use `--port 5001`.
- **`predict.py` and `path.py` are the research tools** and are unaffected by the website. `path.py`
  serves one five-class model with no gate and no rejection; the website demo is a separate service.

**The website demo (localhost only):**
```bash
python -m api.run --port 8000       # inference API: three configurations
cd web && npm install && npm run dev # site at http://localhost:5173, proxying /api
```
- **Default configuration:** Specialist6 (Stage 4, seed 42). The fine-tuned MobileNetV2 (Stage 3) and
  the augmented CNN can be selected in the demo for comparison.
- **Not for public deployment:** the weights derive from ImageNet-pretrained MobileNetV2 and that
  licensing question is unresolved (see [Data, models and licences](#data-models-and-licences)).

**Parts 2–3: gate and Stage 3 open-set system:**
```bash
python train_gate.py --dry-run      # checks manifests, checksums and image files; trains nothing
python train_gate.py                # -> flower_gate.keras (+ threshold, report, plot)
python predict.py path/to/flower.jpg --open-set
python calibrate_open_set.py        # Stage 3 calibration
python evaluate_open_set.py         # Stage 3 one-time test evaluation
```

**Part 4: Stage 4:**
```bash
python train_stage4.py --dry-run
python train_stage4.py --variant control5        # seeds 42, 43, 44
python train_stage4.py --variant specialist6
python open_set_data/stage4/calibrate_specialist6_r2.py
python open_set_data/stage4/calibrate_control5_r2.py
python open_set_data/stage4/evaluate_stage4_r2.py predict
python open_set_data/stage4/evaluate_stage4_r2.py analyse
```

**Re-running a script whose results are already in the repository:** every gate, Stage 3 and Stage 4 script **refuses to overwrite its outputs**, and the committed results are those outputs. To reproduce a result, first move the committed output aside (for example `open_set_data/stage3/open_set_config.json` and `validation_report.json` before `calibrate_open_set.py`), then compare the new file with the committed one. The Stage 4 manifests can be rebuilt the same way with `open_set_data/stage4/build_stage4_manifest.py` and `build_stage4_manifest_r2.py`.

## Tests

```bash
python -m pytest
ruff check .
```

The tests build their own images and stand-in models in memory, so they need no dataset or trained model. They cover:
- image preprocessing;
- dataset discovery and the stratified split;
- the data pipeline;
- the web app's endpoints;
- the open-set pipeline: decisions, threshold edges, scores, loading errors and the `--open-set` command.

Two tests run only when their files are present: one checks the real dataset split against `results/evaluation_cnn.json`, and one runs the real open-set models. Stage 4 code has no unit tests; its scripts do their own checks (dry run, checksums, role guards).

## Limitations

- **Test-set reuse.** See [Which results are fresh](#which-results-are-fresh).
- **Possible leakage in the Kaggle split.** 23 candidate near-duplicate pairs cross train/validation/test (pHash distance ≤ 6 or feature cosine ≥ 0.90), involving 12 test images. Part 1 test accuracy may be slightly inflated. The later stages' role lists exclude these images.
- **Label conflicts.** Four byte-identical images are in both the `rose` and `tulip` folders (training split).
- **Source confound in Stage 4.** "Other" images all come from Oxford and supported-species images from Kaggle. The predeclared check passed, but it covers 4 species and 186 images.
- **Look-alike species.** Daisy- and dandelion-like species (black-eyed susan, colt's foot, barberton daisy) are mostly accepted as supported species. The nine flagged look-alike species have not been tested.
- **Non-flower labels.** Machine-assisted visual review, not human-verified. Only a 300-image random sample was checked by a person; most individual images were not.
- **Seeds and determinism.** Part 1 used one seed per model, and TensorFlow is not fully deterministic.
- **Integration.** The Stage 4 model is evaluation-only. `predict.py --open-set` uses the Stage 3 system.
- **Software versions.** TensorFlow 2.22.0rc0 is a pre-release; other versions may differ slightly.
- **Scores are not probabilities.** Softmax scores are not calibrated probabilities.

## Data, models and licences

- **Code:** MIT License (see `LICENSE`). It covers this repository's code only.
- **Model weights:** not distributed. They are trained on the datasets below, starting from ImageNet-pretrained MobileNetV2, and their terms are being checked.
- **Flowers Recognition (Kaggle, Alexander Mamaev):** https://www.kaggle.com/datasets/alxmamaev/flowers-recognition. The licence is listed as "Unknown" on Kaggle, and the images were collected from Flickr, Google Images and Yandex Images. Not included here.
- **Oxford 102 Category Flower Dataset:** M.-E. Nilsback and A. Zisserman, "Automated flower classification over a large number of classes", ICVGIP 2008. https://www.robots.ox.ac.uk/~vgg/data/flowers/102/. The project page and README give no licence. Not included here.
- **Caltech-256:** G. Griffin, A. Holub and P. Perona, "Caltech-256 Object Category Dataset", Caltech technical report CNS-TR-2007-001, 2007. CaltechDATA, DOI 10.22002/D1.20087, released under Creative Commons Attribution 4.0 International. Not included here.
- **MobileNetV2:** M. Sandler et al., "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
  - **Weights:** downloaded at run time by Keras; the Keras code is under Apache 2.0.
  - **ImageNet:** its terms of access restrict use of the database to non-commercial research and educational purposes. Whether that restriction carries over to pretrained weights is not settled, so treat the trained models as research-only until checked.
- **Libraries:** TensorFlow/Keras (Apache 2.0), NumPy, SciPy and scikit-learn (BSD), Pillow (MIT-CMU), Matplotlib (Matplotlib licence), Flask (BSD).
