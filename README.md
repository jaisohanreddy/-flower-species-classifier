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

**Trained model files (`*.keras`) are not distributed**; licensing checks are pending (see [Data, models and licences](#data-models-and-licences)). The training scripts train new models with the same code and data splits, but they cannot guarantee bit-identical copies of the original audited checkpoints, because TensorFlow training is not fully deterministic (see [Training the models yourself](#training-the-models-yourself)).

## Run it yourself

### What cloning gives you

Cloning this repository **does not give you a working classifier.** It gives
you everything except the two things inference needs:

| In the repository | Not in the repository |
|---|---|
| All source code: training, evaluation, prediction, the inference API, the website | **Trained model weights** (`*.keras`) |
| Frozen manifests, calibration files, thresholds and evaluation results | **Dataset images** (Kaggle, Oxford 102, Caltech-256) |
| The full test suite, which runs without weights or data (tests that need them are skipped) | |

The weights are derived from ImageNet-pretrained MobileNetV2 and from datasets
whose licences are unresolved, so they are **not distributed, not downloadable,
and there is no process for requesting them.** See
[Data, models and licences](#data-models-and-licences).

**What this means in practice.** The website demo
([Running the website demo](#running-the-website-demo)) verifies each
checkpoint against a recorded SHA-256 and refuses anything else, so it runs
only with the original checkpoints. If you do not have those, you can still:

- run the test suite — 216 tests, no weights and no dataset needed (the tests
  that need them are skipped);
- read the complete research record in `results/` and `open_set_data/`;
- browse the website's Research and Models pages with `cd web && npm run dev`
  (the demo will report that the classifier did not respond, which is correct);
- [train your own models](#training-the-models-yourself) and use them through
  the research tools.

### Requirements

| | Version | Notes |
|---|---|---|
| Python | **3.14.0** | TensorFlow 2.22.0rc0 is a pre-release and is not published for every platform or Python version |
| Node.js | **22.22 or newer** (24.18 used here, see `web/.node-version`) | Only for the website |
| Google Chrome | any recent version | Only for `npm run smoke` |

**Tested on macOS only.** Linux and Windows are **unverified** — not known to
fail, simply never run. The pinned TensorFlow pre-release is the most likely
obstacle elsewhere.

### Install

```bash
git clone https://github.com/jaisohanreddy/-flower-species-classifier.git
cd -flower-species-classifier
python3 -m venv .venv
source .venv/bin/activate                        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt    # runtime + pytest + ruff
python -m pytest                                 # 216 tests, no weights needed
```

If the tests pass, your Python environment is correct.

### Training the models yourself

Everything needed to retrain is in the repository: the training scripts, the
frozen manifests, and the SHA-256 of every input image. You supply the
datasets — see [Setup](#setup) for where they go — and follow
[Usage](#usage) in order. Retraining produces new models; it does not
reproduce the original audited checkpoints bit for bit.

Models you train yourself work with the research tools:

```bash
python predict.py photo.jpg --model finetuned    # closed-set, five classes
python predict.py photo.jpg --open-set           # Stage 3: gate + entropy rejection
python path.py --port 5001                       # the original five-class app
```

**The website demo API will refuse them, and this is deliberate.**
TensorFlow training is not fully deterministic, so a retrained model cannot be
expected to reproduce the recorded checksum, and the API refuses any checkpoint
that does not. More importantly, the operating points the
API applies — the gate threshold, the Stage 3 entropy threshold, the
Specialist6 P(other) threshold — were each **calibrated against the original
checkpoints**. They are properties of those specific weights, not constants of
the method. Applying them to a model you trained would produce numbers that
look like results and are not. There is no flag to override this.

Serving your own weights properly means recalibrating each operating point on
your own validation split, then re-running the frozen evaluations to find out
what your models actually do. That is a research exercise, not a configuration
step, and the scripts for it are in the repository
(`calibrate_open_set.py`, `open_set_data/stage4/calibrate_specialist6_r2.py`).
Every one of them refuses to overwrite a committed result, so you would work on
a branch and keep your outputs out of the repository.

### Running the website demo

**Requires the original checkpoints.** Everything runs on your own computer and
no uploaded image leaves your machine.

**1. Check the set-up first**

```bash
python -m api.run --check
```

This verifies every model and calibration file, prints what is present, missing
or different, and exits without starting a server.

**Expected layout:**

```text
flower_model_v2.keras                 augmented CNN (five-class baseline)
flower_mobilenet_finetuned.keras      fine-tuned MobileNetV2 (Stage 3)
flower_gate.keras                     flower gate, used by Stage 3 and Stage 4
open_set_data/stage4/runs_r2/specialist6/seed_42/
├── specialist6.keras                 Specialist6 (Stage 4, the default)
└── classes.json                      its six class names, in order
```

`classes.json`, `gate_threshold.json`,
`open_set_data/stage3/open_set_config.json` and
`open_set_data/stage4/calibration_specialist6_r2.json` are already committed.
Thresholds are always read from those files and never hard-coded into a
decision.

**2. Start the inference API** (terminal 1)

```bash
python -m api.run                # http://127.0.0.1:8000, localhost only
```

It verifies, loads and warms all three models before accepting a request
(about 11 seconds on the development Mac, measured with `--check`; other
machines will differ). Stop it with **Ctrl-C**.

**3. Start the website** (terminal 2)

```bash
cd web
npm install
npm run dev                      # http://localhost:5173
```

Vite proxies `/api` to `http://127.0.0.1:8000`, so the browser reaches the API
same-origin and no CORS configuration is needed. Stop it with **Ctrl-C**.

**4. Classify an image.** Open http://localhost:5173 and drop in a photo.
Specialist6 runs by default; **Test previous models** switches to the
fine-tuned MobileNetV2 or the augmented CNN.

### Environment variables

None are required, and none change how a model scores an image.

| Variable | Where | Effect |
|---|---|---|
| `VITE_API_BASE_URL` | website, build time | Where the API lives. Leave empty for local development, which uses the proxy. |
| `VITE_STATIC_DEPLOYMENT` | website, build time | `true` builds a site with no inference at all, for public static hosting. |
| `PYTHON`, `CHROME_PATH`, `SMOKE_API_PORT`, `SMOKE_WEB_PORT`, `SMOKE_STATIC_WEB_PORT`, `SMOKE_CDP_PORT` | `npm run smoke` | Override the interpreter, browser and ports the browser test uses. |

There is no environment variable that relaxes model verification.

### Verifying that predictions are genuine

The demo is wired to real TensorFlow models, and you can confirm it rather than
take it on trust.

1. **`python -m api.run --check`** compares each checkpoint's SHA-256 with the
   value recorded for it, and prints both when they differ.
2. **`curl -s localhost:8000/api/health`** lists, per pipeline, the output shape
   of every model actually invoked during warm-up — `[1, 6]` for the six-class
   model, `[1, 1]` for the gate's sigmoid. Those shapes exist only if a forward
   pass ran.
3. **Every prediction carries its provenance:** the checkpoint file name and its
   SHA-256, the class names and where they came from, the exact thresholds
   applied and the file each came from, and a `decision_path` with the real
   scores.
4. **Cross-check against the research code.** `python predict.py photo.jpg
   --open-set` runs Stage 3 from the command line, independently of the API,
   and agrees with what the website shows for the fine-tuned MobileNetV2.
5. **Different images give different scores,** and the three models give
   different scores for the same image, even when they agree on the species.
6. **`cd web && npm run smoke`** drives real Chrome against the running stack.

### Troubleshooting

| What you see | What it means |
|---|---|
| `A required model or configuration file is missing` / `file not found` | Run `python -m api.run --check` for the list. A missing checkpoint (or Specialist6's `classes.json` beside it) means the weights are not present: see [What cloning gives you](#what-cloning-gives-you). A missing threshold, calibration or root `classes.json` file is part of the repository: restore it from the repository. |
| `has SHA-256 … expected …` | For a checkpoint: it is not the one this service was calibrated against, its frozen thresholds do not describe it, and it will not be served (see [Training the models yourself](#training-the-models-yourself)). For a committed configuration file: it differs from its audited version; restore it from the repository. |
| `the default pipeline 'specialist6' is unavailable` | The API will not start without its default model. `--check` says why. |
| `pip install` cannot find `tensorflow==2.22.0rc0` | It is a pre-release, not built for every platform or Python version. Python 3.14 on macOS is the tested combination. Relaxing the pin may change predictions, so do not commit such a change. |
| The site loads but says the classifier did not respond | The API is not running, or not on port 8000. The Vite proxy targets `127.0.0.1:8000` specifically. This is also what you see with no weights, and is correct. |
| Port 5000 already in use | On macOS that is usually AirPlay. Only `path.py` defaults to 5000; the API uses 8000. |
| `npm run dev` fails on the Node version | Node 22.22 or newer is required; `web/.node-version` names the version used here. |
| `npm run smoke` reports Chrome was not found | Install Chrome, or set `CHROME_PATH` to its executable. |
| The upload panel refuses a file | It checks type and size, then whether your browser can decode it. A file failing any of those is never sent to the API. |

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
