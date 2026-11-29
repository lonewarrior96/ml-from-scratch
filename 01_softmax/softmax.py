"""Numerically stable softmax and log-softmax, with the softmax backward pass."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def softmax(x: Array, axis: int = -1) -> Array:
    """Softmax along ``axis``. Subtracting the max keeps ``exp`` from overflowing."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def log_softmax(x: Array, axis: int = -1) -> Array:
    """log(softmax(x)) computed as ``x - logsumexp(x)`` so it never takes log(0)."""
    m = np.max(x, axis=axis, keepdims=True)
    lse = m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=True))
    return x - lse


def softmax_backward(y: Array, dy: Array, axis: int = -1) -> Array:
    """Vector-Jacobian product of softmax: given y = softmax(x) and dL/dy, return dL/dx."""
    return y * (dy - np.sum(dy * y, axis=axis, keepdims=True))


def log_softmax_backward(y_log: Array, dy: Array, axis: int = -1) -> Array:
    """Vector-Jacobian product of log-softmax: dL/dx = dy - softmax(x) * sum(dy)."""
    return dy - np.exp(y_log) * np.sum(dy, axis=axis, keepdims=True)
