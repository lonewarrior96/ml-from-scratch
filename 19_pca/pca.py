"""Principal component analysis through the singular value decomposition."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


class PCA:
    def __init__(self, n_components: int) -> None:
        self.n_components = n_components
        self.mean_ = np.zeros(0)
        self.components_ = np.zeros((0, 0))
        self.explained_variance_ = np.zeros(0)
        self.explained_variance_ratio_ = np.zeros(0)
        self.singular_values_ = np.zeros(0)

    def fit(self, X: Array) -> "PCA":
        n = X.shape[0]
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # SVD signs are arbitrary. Make the largest-magnitude entry of each row of Vt
        # positive so results are reproducible.
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        Vt = Vt * signs[:, None]
        var = S**2 / (n - 1)
        k = self.n_components
        self.components_ = Vt[:k]
        self.singular_values_ = S[:k]
        self.explained_variance_ = var[:k]
        self.explained_variance_ratio_ = var[:k] / var.sum()
        return self

    def transform(self, X: Array) -> Array:
        return (X - self.mean_) @ self.components_.T

    def inverse_transform(self, Z: Array) -> Array:
        return Z @ self.components_ + self.mean_
