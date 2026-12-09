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
| Open-set rejection ("not a supported flower") | **Planned. Not implemented in this repository; the binary flower gate has not been trained.** |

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
├── classes.json                 class order used by all models
├── results/                     metrics, classification reports, training curves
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

## Limitations

- **Possible leakage across splits.** The 23 candidate near-duplicate pairs
  (10 train–test, 9 train–validation, 4 validation–test) were found with an
  automated rule: perceptual-hash distance ≤ 6, or cosine similarity ≥ 0.90
  between ImageNet MobileNetV2 features. 12 test images are involved. Reported
  test accuracy may be slightly inflated. The split was not changed after the
  models were trained.
- **Label conflicts.** Four byte-identical images appear in both the `rose`
  and `tulip` folders, all in the training split.
- **Closed-set behaviour.** The model always returns one of the five classes,
  even for photos of other flowers or of objects that are not flowers. The
  displayed score is a softmax output, not a calibrated probability.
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

- **Open-set rejection.** A binary "flower / not a flower" gate in front of the
  species classifier, plus detection of flower species outside the five
  classes. Design and dataset preparation have been explored, but **the binary
  gate has not been trained and no results exist**. It is not part of this
  repository.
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
