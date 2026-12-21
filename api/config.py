"""Frozen constants for the inference API: paths, checksums and thresholds.

No logic and no model access lives here. Every literal was recorded in the
Phase 0 baseline and is re-verified against its in-repo authority when the
service starts (see api.integrity). A mismatch means a frozen research
artefact changed, so the service refuses to serve that pipeline rather than
answer with a model it cannot account for.

Authorities for each hash:
    specialist6 seed 42   open_set_data/stage4/calibration_specialist6_r2.json
    flower gate           open_set_data/stage3/open_set_config.json
    mobilenet finetuned   open_set_data/stage3/open_set_config.json
    flower_model_v2       results/evaluation_cnn.json
    gate_threshold.json   open_set_data/stage3/open_set_config.json
    calibration json      open_set_data/stage4/evaluate_stage4_r2.py (CAL_SHA)
    open_set_config.json  none in the repository: it is the root of trust for
                          the four entries above, so its own hash is pinned
                          here from the Phase 0 baseline.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------- checkpoints
AUGMENTED_CNN_MODEL = BASE_DIR / "flower_model_v2.keras"
FINETUNED_MODEL = BASE_DIR / "flower_mobilenet_finetuned.keras"
GATE_MODEL = BASE_DIR / "flower_gate.keras"
SPECIALIST6_MODEL = (BASE_DIR / "open_set_data" / "stage4" / "runs_r2"
                     / "specialist6" / "seed_42" / "specialist6.keras")

AUGMENTED_CNN_SHA256 = "bc3bb5c57d9e774ccfa73db2d3e8078e8450f9396e0718dd946f04c0a550cdc0"
FINETUNED_SHA256 = "f195614387e8f1d4530fd350e7f488b07193979f898c920e35799fceffdefaf0"
GATE_SHA256 = "c63fb0456ff352bad226f6ba0bb302af33db14587d3637ca57e32c00567e3f4a"
SPECIALIST6_SHA256 = "99c3ca6d2ffc2735657de0e80aabdbeef42e300d4c597b6bf48f848c5a92de75"

# --------------------------------------------------- thresholds and their files
GATE_THRESHOLD_JSON = BASE_DIR / "gate_threshold.json"
STAGE3_CONFIG_JSON = BASE_DIR / "open_set_data" / "stage3" / "open_set_config.json"
SPECIALIST6_CALIBRATION_JSON = (BASE_DIR / "open_set_data" / "stage4"
                                / "calibration_specialist6_r2.json")

GATE_THRESHOLD_SHA256 = "002f26896e0203f32868d7535530ceb7527f8594210416b8827c572b48b4ed8e"
STAGE3_CONFIG_SHA256 = "5a3c0ef750552b87373fcb2ae42ac584cdcff6072eafb07b84efcd0b4a825e0c"
SPECIALIST6_CALIBRATION_SHA256 = "755815b1ea4893b562b40efcfcdd37ef906b19447b7c1867a02487ea2817e0c5"

# Values read from the files above and compared with these literals at load.
GATE_THRESHOLD = 0.8840813636779785
STAGE3_ENTROPY_THRESHOLD = 0.9290598363928799
SPECIALIST6_P_OTHER_THRESHOLD = 0.08527981862425804

SPECIALIST6_SEED = 42

# ---------------------------------------------------------------- class names
ROOT_CLASSES_JSON = BASE_DIR / "classes.json"
SPECIALIST6_CLASSES_JSON = SPECIALIST6_MODEL.parent / "classes.json"

EXPECTED_KNOWN5_CLASSES = ["daisy", "dandelion", "rose", "sunflower", "tulip"]
EXPECTED_SPECIALIST6_CLASSES = EXPECTED_KNOWN5_CLASSES + ["other"]
OTHER_CLASS_NAME = "other"

# ------------------------------------------------------------------- pipelines
SPECIALIST6 = "specialist6"
STAGE3_MOBILENET = "stage3_mobilenet"
AUGMENTED_CNN = "augmented_cnn"

PIPELINE_IDS = (SPECIALIST6, STAGE3_MOBILENET, AUGMENTED_CNN)
PIPELINE_ORDER = PIPELINE_IDS          # the order the selector lists them in
DEFAULT_PIPELINE = SPECIALIST6

# --------------------------------------------------------------------- limits
# Matches web/src/lib/image-file.ts (10 MiB). path.py keeps its own 12 MB cap.
MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 256 * 1024
ACCEPTED_MIME_TYPES = ("image/jpeg", "image/png", "image/webp")
ACCEPTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")

# The API rejects images above this many pixels (413) before decoding them.
# Pillow is set to the same value: it warns above it and raises
# DecompressionBombError above twice it.
MAX_IMAGE_PIXELS = 40_000_000

# ------------------------------------------------------------------- serving
# Localhost only. No CORS, no public deployment: the trained weights derive
# from ImageNet-pretrained MobileNetV2 and that licensing question is open.
BIND_HOST = "127.0.0.1"
DEFAULT_PORT = 8000

# The three outcomes. The enum is shared; the wording per pipeline is not.
OUTCOME_SPECIES = "species"
OUTCOME_UNKNOWN_FLOWER = "unknown_flower"
OUTCOME_NON_FLOWER = "non_flower"

LIVE_PREDICTION_DISCLOSURE = (
    "This is a live prediction on your image, not an evaluation result."
)
