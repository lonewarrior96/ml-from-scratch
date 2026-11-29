"""Adam and AdamW on lists of NumPy arrays, updating them in place."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class Adam:
    """Adam (Kingma and Ba, 2015).

    ``decoupled=False``: L2 penalty added to the gradient (classic Adam with weight decay).
    ``decoupled=True``: AdamW (Loshchilov and Hutter, 2019): weights shrink directly by
    ``lr * weight_decay`` and the penalty never enters the moment estimates.
    """

    def __init__(
        self,
        params: list[Array],
        lr: float = 1e-3,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        decoupled: bool = False,
    ) -> None:
        self.params, self.lr, self.eps = params, lr, eps
        self.beta1, self.beta2 = betas
        self.weight_decay, self.decoupled = weight_decay, decoupled
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[Array]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            if self.weight_decay and self.decoupled:
                p *= 1.0 - self.lr * self.weight_decay
            elif self.weight_decay:
                g = g + self.weight_decay * p
            m *= self.beta1
            m += (1.0 - self.beta1) * g
            v *= self.beta2
            v += (1.0 - self.beta2) * g * g
            p -= self.lr * (m / bc1) / (np.sqrt(v / bc2) + self.eps)


class AdamW(Adam):
    def __init__(self, params: list[Array], lr: float = 1e-3, weight_decay: float = 1e-2,
                 **kw: float) -> None:
        super().__init__(params, lr=lr, weight_decay=weight_decay, decoupled=True, **kw)
