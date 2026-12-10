# Flower Species Classifier

Image classification of five flower species (daisy, dandelion, rose, sunflower,
tulip) with TensorFlow/Keras. The project compares a small CNN trained from
scratch with transfer learning from an ImageNet-pretrained MobileNetV2, and
serves the models through a command-line tool and a local Flask web app.

> **Important limitation: possible test-set leakage.** An automated
> near-duplicate scan of the dataset (perceptual hashing and CNN-feature
> similarity) found **23 candidate near-duplicate pairs that cross the
> train/validation/test split**, involving **12 of the 648 test images**.
> No byte-identical duplicates cross the split, and the candidates have not all
> been manually confirmed. Test accuracies below may therefore be slightly
> optimistic. See [Limitations](#limitations).

## Status

| Component | Status |
|---|---|
| Baseline CNN (earlier version of `train.py`) | Completed, evaluated |
| CNN with training-time augmentation (`train.py`) | Completed, evaluated |
| MobileNetV2 transfer learning, frozen base (`train_mobilenet.py`) | Completed, evaluated |
| MobileNetV2 fine-tuning (`train_mobilenet_finetune.py`) | Completed, evaluated |
| Command-line prediction (`predict.py`) | Working |
| Local web app (`path.py`, Flask) | Working |
| Open-set rejection: flower gate + unknown-flower rejection (`predict.py --open-set`) | **Experimental.** Works end to end, but most unseen flower species are still given a supported name; see [Open-set rejection](#open-set-rejection-experimental) |

Trained model files (`*.keras`) are not included; they are produced by the
training scripts.

## Results

All four models are evaluated on the same held-out test set: 648 images
(daisy 115, dandelion 158, rose 117, sunflower 110, tulip 148).

| Model | Test accuracy (95% CI) | Test loss | Macro F1 | Source |
|---|---|---|---|---|
| Baseline CNN | 0.679 (0.642–0.714) | 0.893 | 0.672 | `results/classification_report_cnn_baseline.txt` |
| CNN + augmentation | 0.741 (0.706–0.773) | 0.738 | 0.738 | `results/classification_report_cnn_v2.txt` |
| MobileNetV2, frozen base | 0.844 (0.814–0.870) | 0.462 | 0.842 | `results/classification_report_mobilenet.txt` |
| MobileNetV2, fine-tuned | **0.861** (0.832–0.886) | 0.439 | 0.859 | `results/classification_report_mobilenet_finetuned.txt` |

Confidence intervals are 95% Wilson intervals for a binomial proportion with
n = 648. The intervals of the two MobileNetV2 variants overlap, so the
fine-tuning gain (+1.7 percentage points) is small relative to test-set
sampling noise. Validation accuracy was 0.861 (frozen) and 0.866 (fine-tuned).

How the numbers were produced:

- **MobileNetV2 rows:** copied unchanged from the reports written by the
  training scripts at training time.
- **CNN rows:** the metrics were not saved when these models were trained, so
  they were measured afterwards with `evaluate_cnn.py`, which only loads the
  saved models and evaluates them (no training). The script rebuilds the split
  twice independently and stops unless it reproduces the exact 648-image
  MobileNetV2 test set (same files, same per-class counts). Details are in
  `results/evaluation_cnn.json`.

Per-class results for the fine-tuned model:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| daisy | 0.911 | 0.800 | 0.852 |
| dandelion | 0.911 | 0.911 | 0.911 |
| rose | 0.836 | 0.829 | 0.833 |
| sunflower | 0.850 | 0.873 | 0.861 |
| tulip | 0.806 | 0.872 | 0.838 |

Rose has the lowest F1 score for every model. Training curves are in
`results/training_history_*.png`.

## Dataset

[Flowers Recognition](https://www.kaggle.com/datasets/alxmamaev/flowers-recognition)
(Kaggle, by Alexander Mamaev): 4,317 JPEG photos of varying size, collected from
the web.

| Class | Images |
|---|---|
| daisy | 764 |
| dandelion | 1,052 |
| rose | 784 |
| sunflower | 733 |
| tulip | 984 |

**Split.** Stratified 70/15/15 split with `sklearn.model_selection.train_test_split`
and seed 42: 3,021 training, 648 validation and 648 test images. Every
training script uses the same split function (`flower_data.load_split`), so
all models see the same test images. Early stopping and model selection use
the validation set only.

## Architecture and training

All models take 128×128 RGB images with raw pixel values in 0–255. Scaling is
done by the first layer inside each model, so the saved models can be applied
directly to resized images.

**Preprocessing.** Images are decoded to RGB and resized to 128×128 with
`tf.image.resize` (bilinear). For prediction, `predict.py` also applies the
image's EXIF orientation before resizing, because TensorFlow's decoder ignores it.

**Augmentation** (training images only, re-sampled every epoch): horizontal
flip, rotation up to ±36°, zoom ±15%, translation ±10%, contrast ±15%.

| Model | Architecture | Training |
|---|---|---|
| Baseline CNN | Rescaling(1/255) → 3 × [Conv 3×3 (32/64/128 filters) + ReLU + MaxPool] → Flatten → Dense 128 + ReLU → Dropout 0.3 → Dense 5 softmax | Adam (default learning rate), up to 50 epochs, early stopping on validation loss (patience 3), no augmentation |
| CNN + augmentation | Same as baseline | As above with augmentation; patience 8 |
| MobileNetV2, frozen | Rescaling to [−1, 1] → MobileNetV2 (ImageNet weights, frozen) → GlobalAveragePooling → Dropout 0.2 → Dense 5 softmax | Adam, learning rate 1e-3, up to 30 epochs, patience 5, augmentation |
| MobileNetV2, fine-tuned | The frozen model with layers from `block_14_expand` onward unfrozen | Adam, learning rate 1e-5, up to 20 epochs, patience 5, augmentation |

All runs use seed 42 and `restore_best_weights=True`, so the weights from the
epoch with the lowest validation loss are kept.

The baseline CNN (`flower_model.keras`) was trained by an earlier version of
`train.py` without augmentation and with patience 3. The current `train.py`
trains the augmented model and saves it as `flower_model_v2.keras`.

## Repository layout

```text
.
├── flower_data.py               dataset discovery, split and image pipeline (shared)
├── train.py                     CNN with augmentation (writes flower_model_v2.keras)
├── train_mobilenet.py           MobileNetV2 transfer learning, frozen base
├── train_mobilenet_finetune.py  MobileNetV2 fine-tuning (needs the frozen model)
├── evaluate_cnn.py              evaluation-only script for the two CNN models
├── predict.py                   command-line prediction; shared preprocessing
├── path.py                      local Flask web app
├── open_set.py                  open-set pipeline: gate + specialist + unknown-flower rejection
├── open_set_eval.py             data roles and metrics for the two scripts below
├── calibrate_open_set.py        fit and choose the rejection method (validation data only)
├── evaluate_open_set.py         one-time test evaluation of the frozen open-set system
├── gate_threshold.json          flower-gate decision threshold
├── classes.json                 class order used by all models
├── results/                     metrics, classification reports, training curves
├── open_set_data/stage3/        open-set calibration config, validation and test reports
├── tests/                       unit tests (no dataset or trained model needed)
├── data/flowers/README.txt      where to put the dataset
├── requirements.txt
├── requirements-dev.txt         test and lint tools
└── LICENSE
```

## Setup

Tested with **Python 3.14.0** and **TensorFlow 2.22.0rc0** on macOS. TensorFlow
2.22.0rc0 is a pre-release. If it is not available for your platform, a recent
stable TensorFlow release with a matching Python version is likely to work, but
other versions have not been tested.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Download the dataset and place the five class folders in `data/flowers/`
(see `data/flowers/README.txt`).

## Usage

Train. Each script writes its own model file; re-running a script replaces
that script's output.

```bash
python train.py                    # CNN with augmentation  -> flower_model_v2.keras
python train_mobilenet.py          # frozen MobileNetV2      -> flower_mobilenet.keras
python train_mobilenet_finetune.py # fine-tuned MobileNetV2  -> flower_mobilenet_finetuned.keras
```

Evaluate the saved CNN models. This is evaluation only: it needs
`flower_model.keras` and `flower_model_v2.keras`, writes to `results/` and
refuses to overwrite existing results.

```bash
python evaluate_cnn.py
```

Predict a single image:

```bash
python predict.py path/to/flower.jpg --model finetuned
```

`--model` accepts `original`, `v2`, `mobilenet`, `finetuned` or a `.keras` file
name (default: `original`).

Run the web app (fine-tuned MobileNetV2 by default):

```bash
python path.py                     # http://127.0.0.1:5000
python path.py --model v2 --port 5001
```

On macOS, port 5000 may be taken by the AirPlay Receiver; use `--port 5001`.
The app accepts JPG, PNG and WEBP images up to 12 MB and runs locally only.
The web app uses the closed-set classifier only.

## Open-set rejection (experimental)

`predict.py --open-set` gives one of three answers: **not a flower**,
**unknown flower** (not one of the five species), or a **supported species**.

1. **Flower gate** (`flower_gate.keras`): a binary flower / not-a-flower
   classifier on a frozen MobileNetV2 base. Images scoring below the threshold
   in `gate_threshold.json` (0.8841, chosen for 5% flower rejection on
   validation) are reported as not a flower.
2. **Species specialist**: the fine-tuned MobileNetV2
   (`flower_mobilenet_finetuned.keras`).
3. **Unknown-flower rejection** (`open_set.py`): the entropy of the
   specialist's softmax output. Above 0.9291 the image is reported as an
   unknown flower; otherwise the top species is returned.

```bash
python predict.py path/to/flower.jpg --open-set
```

**How the method and threshold were chosen.** Calibration
(`calibrate_open_set.py`) used only the Kaggle training and validation images,
plus 21 Oxford 102 species held out for validation. It compared five methods:

- confidence-based: maximum softmax probability, margin and entropy;
- embedding-based: Mahalanobis distance and k-nearest-neighbour distance on the
  specialist's 1280-d features.

Each method's threshold was set so that 5% of known validation flowers are
rejected. Entropy rejected the most unknown flowers on validation (26%). The
embedding methods were close to chance: AUROC 0.45 and 0.62.

**Test results.** `evaluate_open_set.py` was run once, with everything frozen,
on 647 Kaggle test images, 1,383 images of 20 further Oxford species (used for
nothing else) and 2,109 non-flower images:

| | Correct answer | Main error |
|---|---|---|
| Supported flowers | 78.5% correct species | 14.4% rejected (8.5% by the gate, 5.9% as unknown); 7.1% wrong species |
| Unknown flowers | 17.1% "unknown flower" | **79.8% given a supported species** (mostly rose or tulip) |
| Non-flowers | 99.8% "not a flower" | 0.24% given a species |

Unknown-flower rejection alone: 17.7% of unknown flowers rejected, against
7.4% of known flowers (AUROC 0.75). The specialist was trained on five classes
only and confidently assigns most unseen species to one of them. Full results,
per class and per species, are in `open_set_data/stage3/STAGE3_REPORT.md`.

**What is included and what must be supplied.**

- **Included:** the pipeline code (`open_set.py`), the gate threshold
  (`gate_threshold.json`) and the calibration result
  (`open_set_data/stage3/open_set_config.json`, which holds the selected
  method and every method's threshold). The calibration and evaluation scripts
  and their reports (`validation_report.json`, `test_report.json`) are in
  the same folder.
- **Supplied separately:** two model files, which go in the project folder.
  - `flower_mobilenet_finetuned.keras` is produced by
    `train_mobilenet_finetune.py`.
  - `flower_gate.keras` was trained separately; its training script and
    dataset manifests are not part of this repository.
- **Not included:** the rejector parameters (class means, covariance and
  nearest-neighbour bank, 30 MB). They are needed only for the embedding
  methods, not for the selected entropy method.

`calibrate_open_set.py` and `evaluate_open_set.py` show exactly how the
reported numbers were produced. Re-running them needs more than this
repository: the Oxford 102 and Caltech-256 images, plus the local
data-preparation files that define the species-disjoint splits and the gate's
input checks.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests generate their own images in memory and need no dataset or
trained model. They cover image preprocessing (output shape and pixel range,
EXIF rotation, decoding identical to the training pipeline, rejection of
unreadable files), the ranking of class scores, dataset discovery, the
stratified split and the data pipeline, and the web app's endpoints (using a
tiny stand-in Keras model): successful predictions, missing or unreadable
uploads, size limits, and missing or mismatched model files. When the dataset
is present, one more test checks that the split still reproduces the exact
648-image test set recorded in `results/evaluation_cnn.json`.

`tests/test_open_set.py` covers the open-set pipeline with stand-in models:
- supported, unknown and non-flower decisions;
- behaviour exactly at each threshold;
- the confidence and distance scores;
- loading, with clear errors for missing or mismatched files;
- the `--open-set` command-line mode, including unreadable images.

When the trained models and calibration files are present, one more test loads
and runs the real system.

## Limitations

- **Possible leakage across splits.** The 23 candidate near-duplicate pairs
  (10 train–test, 9 train–validation, 4 validation–test) were found with an
  automated rule: perceptual-hash distance ≤ 6, or cosine similarity ≥ 0.90
  between ImageNet MobileNetV2 features. 12 test images are involved. Reported
  test accuracy may be slightly inflated. The split was not changed after the
  models were trained.
- **Label conflicts.** Four byte-identical images appear in both the `rose`
  and `tulip` folders, all in the training split.
- **Closed-set behaviour.** Without `--open-set`, the model always returns one
  of the five classes, even for photos of other flowers or of objects that are
  not flowers. With `--open-set`, non-flowers are mostly rejected, but about
  80% of unseen flower species are still given a supported name. The displayed
  score is a softmax output, not a calibrated probability.
- **Small test set and single run.** There are 648 test images and one training
  run per model (seed 42). With no repeated runs or cross-validation,
  run-to-run variance is not measured.
- **Model comparison on one test set.** All four models were compared on the
  same test set, which slightly favours whichever variant happens to suit it.
- **Web-collected data.** Image quality, framing and backgrounds vary, and some
  images contain several flowers or other objects.
- **Pre-release TensorFlow.** Results were obtained with TensorFlow
  2.22.0rc0; other versions may give slightly different numbers.

## Planned work

- **Better unknown-flower rejection.** Retrain the specialist with an explicit
  "other flower" class or outlier exposure, using the Oxford training species
  that were held back for this purpose (disjoint from the validation and test
  species). Evaluate it on a fresh held-out set, because the current Oxford
  test species have now been used once.
- A de-duplicated, group-aware split to remove the leakage described above.
- Repeated runs with different seeds to report variance.

## Data, models and licences

- **Code:** MIT License (see `LICENSE`), covering the code in this repository
  only.
- **Flowers Recognition dataset:** Alexander Mamaev, Kaggle,
  https://www.kaggle.com/datasets/alxmamaev/flowers-recognition. Not included
  in this repository; see the dataset page for its licence terms. The images
  were collected from web sources and may carry their original authors' rights.
- **MobileNetV2:** M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen,
  "MobileNetV2: Inverted Residuals and Linear Bottlenecks", CVPR 2018.
  The ImageNet-pretrained weights are downloaded by Keras
  (`tf.keras.applications.MobileNetV2`), are subject to their own terms, and
  are not included here.
- **Libraries:** TensorFlow/Keras (Apache 2.0), NumPy (BSD), scikit-learn
  (BSD), Pillow (MIT-CMU), Matplotlib (Matplotlib licence), Flask (BSD).
