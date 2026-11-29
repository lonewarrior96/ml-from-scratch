"""Binary logistic regression with an L2 penalty, fitted by Newton's method."""

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sigmoid(z: Array) -> Array:
    """Stable for large |z|: never evaluates exp of a large positive number."""
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def objective(w: Array, b: float, X: Array, y: Array, C: float) -> tuple[float, Array, float]:
    """0.5 ||w||^2 + C * sum(log-loss); the intercept is not penalised.
    Returns (value, dJ/dw, dJ/db)."""
    z = X @ w + b
    # log(1 + exp(-z)) for y = 1 and log(1 + exp(z)) for y = 0, without overflow.
    loss = np.logaddexp(0.0, np.where(y == 1, -z, z)).sum()
    r = sigmoid(z) - y
    return 0.5 * w @ w + C * loss, w + C * X.T @ r, float(C * r.sum())


class LogisticRegression:
    """Same objective as ``sklearn.linear_model.LogisticRegression(C=C)`` (L2, intercept)."""

    def __init__(self, C: float = 1.0, tol: float = 1e-10, max_iter: int = 100) -> None:
        self.C, self.tol, self.max_iter = C, tol, max_iter
        self.coef_ = np.zeros(0)
        self.intercept_ = 0.0

    def fit(self, X: Array, y: Array) -> "LogisticRegression":
        n, d = X.shape
        Xb = np.hstack([X, np.ones((n, 1))])
        theta = np.zeros(d + 1)
        reg = np.eye(d + 1)
        reg[-1, -1] = 0.0  # no penalty on the intercept
        for _ in range(self.max_iter):
            p = sigmoid(Xb @ theta)
            grad = reg @ theta + self.C * Xb.T @ (p - y)
            hess = reg + self.C * (Xb.T * (p * (1 - p))) @ Xb
            step = np.linalg.solve(hess, grad)
            theta -= step
            if np.max(np.abs(step)) < self.tol:
                break
        self.coef_, self.intercept_ = theta[:-1], float(theta[-1])
        return self

    def predict_proba(self, X: Array) -> Array:
        p1 = sigmoid(X @ self.coef_ + self.intercept_)
        return np.column_stack([1 - p1, p1])

    def predict(self, X: Array) -> Array:
        return (X @ self.coef_ + self.intercept_ > 0).astype(int)
