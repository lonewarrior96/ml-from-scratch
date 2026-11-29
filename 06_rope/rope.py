"""Rotary position embedding (RoPE) in both common layouts."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def rope_angles(positions: NDArray, dim: int, base: float = 10000.0) -> Array:
    """Angles m * theta_i for each position m and frequency i: shape (L, dim // 2)."""
    if dim % 2:
        raise ValueError("RoPE needs an even feature dimension")
    inv_freq = base ** (-np.arange(0, dim, 2) / dim)  # theta_i = base^(-2i/d)
    return np.asarray(positions, dtype=np.float64)[:, None] * inv_freq[None, :]


def apply_rope(
    x: Array, positions: NDArray, base: float = 10000.0, interleaved: bool = False
) -> Array:
    """Rotate feature pairs of ``x`` (..., L, D) by position-dependent angles.

    interleaved=False pairs feature i with i + D/2 (GPT-NeoX / Hugging Face layout).
    interleaved=True pairs features (2i, 2i + 1) (original paper / Meta LLaMA layout).
    """
    ang = rope_angles(positions, x.shape[-1], base)
    cos, sin = np.cos(ang), np.sin(ang)
    if interleaved:
        x1, x2 = x[..., 0::2], x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = x1 * cos - x2 * sin
        out[..., 1::2] = x1 * sin + x2 * cos
        return out
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return np.concatenate([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1)
