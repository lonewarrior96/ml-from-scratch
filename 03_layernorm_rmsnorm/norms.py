"""LayerNorm and RMSNorm over the last axis, forward and hand-derived backward."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


@dataclass
class LayerNormCache:
    x_hat: Array
    inv_std: Array
    gamma: Array


@dataclass
class RMSNormCache:
    x: Array
    inv_rms: Array
    gamma: Array


def layernorm_forward(
    x: Array, gamma: Array, beta: Array, eps: float = 1e-5
) -> tuple[Array, LayerNormCache]:
    mu = x.mean(axis=-1, keepdims=True)
    var = x.var(axis=-1, keepdims=True)  # biased variance, as in the paper and PyTorch
    inv_std = 1.0 / np.sqrt(var + eps)
    x_hat = (x - mu) * inv_std
    return gamma * x_hat + beta, LayerNormCache(x_hat, inv_std, gamma)


def layernorm_backward(dy: Array, cache: LayerNormCache) -> tuple[Array, Array, Array]:
    """Return (dx, dgamma, dbeta)."""
    reduce_axes = tuple(range(dy.ndim - 1))
    dgamma = (dy * cache.x_hat).sum(axis=reduce_axes)
    dbeta = dy.sum(axis=reduce_axes)
    g = dy * cache.gamma  # gradient with respect to x_hat
    dx = cache.inv_std * (
        g
        - g.mean(axis=-1, keepdims=True)
        - cache.x_hat * (g * cache.x_hat).mean(axis=-1, keepdims=True)
    )
    return dx, dgamma, dbeta


def rmsnorm_forward(x: Array, gamma: Array, eps: float = 1e-6) -> tuple[Array, RMSNormCache]:
    inv_rms = 1.0 / np.sqrt((x * x).mean(axis=-1, keepdims=True) + eps)
    return gamma * x * inv_rms, RMSNormCache(x, inv_rms, gamma)


def rmsnorm_backward(dy: Array, cache: RMSNormCache) -> tuple[Array, Array]:
    """Return (dx, dgamma)."""
    reduce_axes = tuple(range(dy.ndim - 1))
    x_hat = cache.x * cache.inv_rms
    dgamma = (dy * x_hat).sum(axis=reduce_axes)
    g = dy * cache.gamma
    dx = cache.inv_rms * (g - x_hat * (g * x_hat).mean(axis=-1, keepdims=True))
    return dx, dgamma
