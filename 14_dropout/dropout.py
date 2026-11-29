"""Inverted dropout: forward and backward, with train and eval modes."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def dropout_forward(
    x: Array, p: float, training: bool, rng: np.random.Generator
) -> tuple[Array, Array | None]:
    """Zero each element with probability ``p`` and scale survivors by 1 / (1 - p), so the
    expected output equals ``x``. In eval mode (or p = 0) it is the identity.
    Returns (output, mask); mask already includes the scale and is None in eval mode."""
    if not 0.0 <= p <= 1.0:
        raise ValueError("p must be in [0, 1]")
    if not training or p == 0.0:
        return x, None
    if p == 1.0:
        mask = np.zeros_like(x)
    else:
        mask = (rng.random(x.shape) >= p) / (1.0 - p)
    return x * mask, mask


def dropout_backward(dy: Array, mask: Array | None) -> Array:
    """The same mask (and scale) that was applied in the forward pass."""
    return dy if mask is None else dy * mask
