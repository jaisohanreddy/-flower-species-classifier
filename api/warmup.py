"""Warm-up helpers.

A synthetic image routed through a pipeline's classify() can be rejected by
the flower gate, which short-circuits before the downstream classifier runs
and leaves its graph untraced. Every pipeline therefore warms each model it
owns by calling that model directly, so no gate decision can skip anything.
"""
import numpy as np

from api.errors import IntegrityError
from api.preprocess import IMG_SIZE


def make_warm_batch():
    """A valid-shape, valid-range batch: (1, 128, 128, 3) float32 in 0-255.

    Mid-grey rather than zeros, so the batch resembles real decoded input.
    The content is irrelevant to warm-up, because models are invoked directly
    rather than through any gate decision.
    """
    return np.full((1, *IMG_SIZE, 3), 127.5, dtype=np.float32)


def assert_shape(name, got, expected):
    """An output of the expected shape can only exist if that model ran."""
    if tuple(got) != tuple(expected):
        raise IntegrityError(
            f"warm-up: {name} produced output of shape {tuple(got)}, expected {tuple(expected)}"
        )
    return tuple(got)
