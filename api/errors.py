"""Error types and the fixed client-facing messages.

Deliberately free of any TensorFlow or Pillow import, so it can be used by
code paths that must not pull in the model runtime. The tuple of expected
image-decoding exceptions lives in api.preprocess, which already depends on
the runtime through predict.prepare_image.

Client messages are fixed strings. Exception text, tracebacks, filesystem
paths and the client-supplied filename never reach a response body.
"""


class ApiError(Exception):
    """Base class for errors this package raises deliberately."""


class IntegrityError(ApiError):
    """A checkpoint, threshold, class list or model shape failed verification."""


class MissingArtefact(IntegrityError):
    """A required model or configuration file is not present on disk."""


class PipelineUnavailable(ApiError):
    """A pipeline failed verification, loading or warm-up and cannot serve."""


class InvariantViolation(ApiError):
    """A result failed the decision_path invariants: a programming error."""


class ImageTooLarge(ApiError):
    """The image's pixel dimensions exceed the limit; it is never decoded."""


# code -> (http status, client-facing message)
CLIENT_ERRORS = {
    "image_missing": (400, "Please choose an image."),
    "image_unreadable": (
        400,
        "This file could not be read as an image. Please use a JPG, PNG or WebP file.",
    ),
    "unsupported_type": (
        415,
        "That file type is not supported. Please choose a JPG, PNG or WebP image.",
    ),
    "image_too_large": (413, "That image is larger than 10 MB. Please choose a smaller file."),
    "image_dimensions_too_large": (
        413,
        "That image's dimensions are too large. Please choose an image under 40 megapixels.",
    ),
    "unknown_pipeline": (422, "Unknown model. Choose one of the models this demo offers."),
    "method_not_allowed": (405, "That request method is not allowed for this endpoint."),
    "pipeline_unavailable": (
        503,
        "That model is not available right now. The server could not verify or load it.",
    ),
    "internal_error": (500, "Something went wrong while processing this image."),
}
