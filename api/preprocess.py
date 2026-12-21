"""The one piece of inference code all three pipelines share.

predict.prepare_image is re-exported unchanged and unwrapped: it decodes with
tf.io.decode_image where TensorFlow supports the format (byte-identical to the
training pipeline), falls back to Pillow for WEBP and for EXIF-rotated photos,
resizes bilinearly to 128x128 and keeps pixels in 0-255. Every model carries
its own Rescaling layer, so this module must never normalise.

EXPECTED_DECODE_ERRORS lives here rather than in api.errors because it needs
the TensorFlow exception type, and api.errors is kept runtime-free.
"""
import io

import tensorflow as tf
from PIL import Image, UnidentifiedImageError

from api import config
from api.errors import ImageTooLarge
from predict import IMG_SIZE, prepare_image

# Pillow warns above this and raises DecompressionBombError above twice it.
# Set explicitly here rather than relying on Pillow's default; this is API-owned
# process configuration and changes nothing in predict.py.
Image.MAX_IMAGE_PIXELS = config.MAX_IMAGE_PIXELS

# Problems with the uploaded image itself. These are the caller's fault and
# map to 400. Anything else that escapes prepare_image is a bug or an
# environment failure and must surface as 500, never as "invalid image".
EXPECTED_DECODE_ERRORS = (
    UnidentifiedImageError,
    Image.DecompressionBombError,
    OSError,
    SyntaxError,
    ValueError,
    tf.errors.InvalidArgumentError,
)



def check_image_dimensions(data):
    """Reject images over config.MAX_IMAGE_PIXELS before any pixel is decoded.

    Pillow only warns between MAX_IMAGE_PIXELS and twice that, and the
    TensorFlow decoder has no pixel limit, so a small, highly compressible
    upload could otherwise expand to hundreds of megabytes. Image.open reads
    the header only. Files Pillow cannot identify are left for prepare_image,
    which reports them as unreadable.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            width, height = image.size
    except Image.DecompressionBombError as error:
        raise ImageTooLarge from error
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return
    if width * height > config.MAX_IMAGE_PIXELS:
        raise ImageTooLarge


__all__ = ["EXPECTED_DECODE_ERRORS", "IMG_SIZE", "check_image_dimensions", "prepare_image"]
