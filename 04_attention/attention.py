"""Scaled dot-product attention with boolean, causal and padding masks."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def causal_mask(len_q: int, len_k: int) -> NDArray[np.bool_]:
    """True where query i may look at key j. Queries are aligned to the end of the keys,
    so with a cache of earlier keys (len_k > len_q) the last query sees every key."""
    offset = len_k - len_q
    return np.tril(np.ones((len_q, len_k), dtype=bool), k=offset)


def padding_mask(lengths: NDArray[np.int64], len_k: int) -> NDArray[np.bool_]:
    """(B, 1, 1, Lk) mask that hides key positions at or beyond each sequence's length."""
    return (np.arange(len_k)[None, :] < lengths[:, None])[:, None, None, :]


def scaled_dot_product_attention(
    q: Array,
    k: Array,
    v: Array,
    mask: NDArray[np.bool_] | None = None,
    causal: bool = False,
    scale: float | None = None,
) -> tuple[Array, Array]:
    """softmax(q k^T / sqrt(d) + mask) v.

    q: (..., Lq, D), k: (..., Lk, D), v: (..., Lk, Dv). ``mask`` broadcasts to
    (..., Lq, Lk) and is True where attention is allowed. Rows with no allowed key
    return zeros instead of NaN. Returns (output (..., Lq, Dv), weights (..., Lq, Lk)).
    """
    d = q.shape[-1]
    scale = 1.0 / np.sqrt(d) if scale is None else scale
    scores = (q @ np.swapaxes(k, -1, -2)) * scale

    allowed = np.ones(scores.shape, dtype=bool)
    if mask is not None:
        allowed = allowed & mask
    if causal:
        allowed = allowed & causal_mask(q.shape[-2], k.shape[-2])

    scores = np.where(allowed, scores, -np.inf)
    row_max = scores.max(axis=-1, keepdims=True)
    row_max = np.where(np.isfinite(row_max), row_max, 0.0)
    e = np.where(allowed, np.exp(scores - row_max), 0.0)
    denom = e.sum(axis=-1, keepdims=True)
    weights = np.divide(e, denom, out=np.zeros_like(e), where=denom > 0)
    return weights @ v, weights
