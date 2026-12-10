import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError

IMG_SIZE = (128, 128)
BASE_DIR = Path(__file__).resolve().parent
CLASSES_PATH = BASE_DIR / "classes.json"

# Short names for the trained models. A file name in the project folder can
# also be passed instead of a short name.
MODELS = {
    "original": "flower_model.keras",
    "v2": "flower_model_v2.keras",
    "mobilenet": "flower_mobilenet.keras",
    "finetuned": "flower_mobilenet_finetuned.keras",
}
DEFAULT_MODEL = "original"


class ModelLoadError(Exception):
    """A model or classes.json is missing or does not fit together."""


def resolve_model_path(choice):
    """Turn a short name (e.g. 'finetuned') or file name into a full path."""
    return BASE_DIR / MODELS.get(choice, choice)


def load_model_and_classes(model_path):
    """Load a model and classes.json, and check that they match."""
    model_path = Path(model_path)
    if not model_path.is_file():
        raise ModelLoadError(
            f"Model file not found: {model_path.name}. Train it first, or "
            f"choose another model ({', '.join(MODELS)})."
        )
    if not CLASSES_PATH.is_file():
        raise ModelLoadError("classes.json not found. Run `python train.py` first.")

    try:
        model = tf.keras.models.load_model(model_path)
    except Exception as error:
        raise ModelLoadError(f"Could not load {model_path.name}: {error}") from error
    with CLASSES_PATH.open(encoding="utf-8") as file:
        class_names = json.load(file)

    if model.output_shape[-1] != len(class_names):
        raise ModelLoadError(
            f"{model_path.name} has {model.output_shape[-1]} outputs but "
            f"classes.json lists {len(class_names)} classes."
        )
    return model, class_names


# Formats that TensorFlow can decode, the same decoder used in training.
TF_FORMATS = {"JPEG", "PNG", "BMP", "GIF"}
EXIF_ORIENTATION = 0x0112


def prepare_image(data):
    """Convert image file bytes into the model input: shape (1, 128, 128, 3).

    - Decoding uses tf.io.decode_image and resizing uses tf.image.resize
      (bilinear), exactly as in training. Pillow decodes JPEGs slightly
      differently, which changed a few test-set predictions.
    - Pillow is used to check the file, and to decode it only when the photo
      must be rotated by its EXIF tag (TensorFlow ignores that tag) or the
      format is not supported by TensorFlow (for example WEBP).
    - Pixels stay in the 0-255 range. Every model has its own Rescaling
      layer (/255 for the CNNs, to [-1, 1] for MobileNetV2), so scaling here
      would apply it twice.
    """
    with Image.open(io.BytesIO(data)) as image:
        image.verify()  # raises an error for unreadable or corrupt files
    with Image.open(io.BytesIO(data)) as image:
        needs_rotation = image.getexif().get(EXIF_ORIENTATION, 1) != 1
        if image.format in TF_FORMATS and not needs_rotation:
            array = tf.io.decode_image(data, channels=3, expand_animations=False)
        else:
            image = ImageOps.exif_transpose(image).convert("RGB")
            array = np.asarray(image, dtype=np.float32)
    array = tf.image.resize(array, IMG_SIZE).numpy()
    return array[None, ...]


def rank_scores(model, class_names, batch):
    """Return (name, probability) pairs sorted from most to least likely."""
    probabilities = model.predict(batch, verbose=0)[0]
    return sorted(
        zip(class_names, probabilities.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )


def open_set_lines(result):
    """Text lines for a three-way open-set result (see open_set.decide)."""
    gate_line = (f"Flower gate score: {result['gate_score']:.4f} "
                 f"(threshold {result['gate_threshold']:.4f})")
    if result["decision"] == "non_flower":
        lines = ["Decision: not a flower", gate_line]
    else:
        lines = ["Decision: " + ("unknown flower (not one of the five supported species)"
                                 if result["decision"] == "unknown_flower"
                                 else f"supported flower: {result['species']}"),
                 gate_line,
                 (f"Unknown-flower score: {result['unknown_score']:.4f} "
                  f"(rejected above {result['unknown_threshold']:.4f})")]
    lines.append("\nSpecialist class scores:")
    lines += [f"{name:15s} {score:.2%}" for name, score in result["class_scores"]]
    return lines


def run_open_set(batch):
    """Gate -> specialist -> unknown-flower rejection. Exits on load errors."""
    import open_set
    try:
        system = open_set.load_system()
    except open_set.OpenSetLoadError as error:
        sys.exit(f"Error: {error}")
    result = system.classify(batch)[0]
    print(f"Open-set mode: flower gate + {open_set.SPECIALIST_MODEL.name} "
          f"+ {system.method} rejection")
    print("\n".join(open_set_lines(result)))


def main():
    parser = argparse.ArgumentParser(description="Classify a flower image.")
    parser.add_argument("image", help="Path to a JPG, JPEG, or PNG image")
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help=f"One of {', '.join(MODELS)} or a .keras file in the project "
             f"folder (default: {DEFAULT_MODEL} = {MODELS[DEFAULT_MODEL]})",
    )
    parser.add_argument(
        "--open-set", action="store_true",
        help="three-way decision: not a flower / unknown flower / supported "
             "species (flower gate + fine-tuned MobileNetV2; --model is ignored)",
    )
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.is_file():
        sys.exit(f"Error: image not found: {image_path}")

    try:
        batch = prepare_image(image_path.read_bytes())
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError,
            tf.errors.InvalidArgumentError):
        sys.exit(f"Error: {image_path.name} is not a readable image file.")

    if args.open_set:
        run_open_set(batch)
        return

    model_path = resolve_model_path(args.model)
    try:
        model, class_names = load_model_and_classes(model_path)
    except ModelLoadError as error:
        sys.exit(f"Error: {error}")

    scores = rank_scores(model, class_names, batch)
    best_name, best_score = scores[0]
    print(f"Model: {model_path.name}")
    print(f"Predicted flower: {best_name}")
    print(f"Model score: {best_score:.2%}")
    print("\nAll class scores:")
    for name, score in scores:
        print(f"{name:15s} {score:.2%}")


if __name__ == "__main__":
    main()
