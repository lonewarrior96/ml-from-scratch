"""Batch normalisation for (N, C) or (N, C, H, W) inputs, with train and eval modes."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class BatchNorm:
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1) -> None:
        self.eps, self.momentum = eps, momentum
        self.gamma = np.ones(num_features)
        self.beta = np.zeros(num_features)
        self.running_mean = np.zeros(num_features)
        self.running_var = np.ones(num_features)
        self.training = True
        self._cache: tuple[Array, Array, tuple[int, ...]] | None = None

    @staticmethod
    def _axes(x: Array) -> tuple[int, ...]:
        return (0,) + tuple(range(2, x.ndim))  # every axis except channels

    @staticmethod
    def _bcast(v: Array, x: Array) -> Array:
        return v.reshape((1, -1) + (1,) * (x.ndim - 2))

    def forward(self, x: Array) -> Array:
        axes = self._axes(x)
        if self.training:
            mean = x.mean(axis=axes)
            var = x.var(axis=axes)  # biased: used to normalise this batch
            m = x.size // x.shape[1]
            unbiased = var * m / (m - 1)  # unbiased: used for the running estimate
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * mean
            self.running_var = (1 - self.momentum) * self.running_var + self.momentum * unbiased
        else:
            mean, var = self.running_mean, self.running_var
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - self._bcast(mean, x)) * self._bcast(inv_std, x)
        self._cache = (x_hat, inv_std, axes)
        return self._bcast(self.gamma, x) * x_hat + self._bcast(self.beta, x)

    def backward(self, dy: Array) -> tuple[Array, Array, Array]:
        """Return (dx, dgamma, dbeta) for the most recent forward call."""
        if self._cache is None:
            raise RuntimeError("call forward first")
        x_hat, inv_std, axes = self._cache
        dgamma = (dy * x_hat).sum(axis=axes)
        dbeta = dy.sum(axis=axes)
        g = dy * self._bcast(self.gamma, dy)
        scale = self._bcast(inv_std, dy)
        if not self.training:  # statistics are constants in eval mode
            return g * scale, dgamma, dbeta
        dx = scale * (
            g
            - g.mean(axis=axes, keepdims=True)
            - x_hat * (g * x_hat).mean(axis=axes, keepdims=True)
        )
        return dx, dgamma, dbeta
