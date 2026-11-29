"""Cross-entropy loss over logits with label smoothing and an ignore index."""

import numpy as np
from numpy.typing import NDArray


def _log_softmax(x: NDArray[np.float64]) -> NDArray[np.float64]:
    m = x.max(axis=-1, keepdims=True)
    return x - (m + np.log(np.exp(x - m).sum(axis=-1, keepdims=True)))


def smoothed_targets(targets: NDArray[np.int64], num_classes: int, smoothing: float) -> NDArray:
    """Target distribution q = (1 - eps) * one_hot + eps / C."""
    q = np.full((targets.shape[0], num_classes), smoothing / num_classes)
    q[np.arange(targets.shape[0]), targets] += 1.0 - smoothing
    return q


def cross_entropy(
    logits: NDArray[np.float64],
    targets: NDArray[np.int64],
    label_smoothing: float = 0.0,
    ignore_index: int = -100,
) -> tuple[float, NDArray[np.float64]]:
    """Mean cross-entropy and its gradient with respect to ``logits``.

    logits: (N, C) unnormalised scores. targets: (N,) class ids; rows equal to
    ``ignore_index`` add nothing to the loss and get zero gradient. The mean is taken
    over the rows that are kept.
    """
    n, c = logits.shape
    keep = targets != ignore_index
    n_keep = int(keep.sum())
    grad = np.zeros_like(logits)
    if n_keep == 0:
        return float("nan"), grad

    logp = _log_softmax(logits[keep])
    q = smoothed_targets(targets[keep], c, label_smoothing)
    loss = float(-(q * logp).sum() / n_keep)
    grad[keep] = (np.exp(logp) - q) / n_keep
    return loss, grad
