"""k-means with k-means++ seeding and Lloyd iterations."""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def sq_dists(X: Array, C: Array) -> Array:
    """Squared Euclidean distances (n, k), clipped at 0 against rounding."""
    d = (X**2).sum(1)[:, None] - 2 * X @ C.T + (C**2).sum(1)[None, :]
    return np.maximum(d, 0.0)


def kmeans_plus_plus(X: Array, k: int, rng: np.random.Generator) -> Array:
    """First centre uniformly at random; each next centre with probability proportional to
    the squared distance to the nearest centre chosen so far (D^2 sampling)."""
    n = X.shape[0]
    centres = [X[rng.integers(n)]]
    closest = sq_dists(X, centres[0][None, :])[:, 0]
    for _ in range(1, k):
        total = closest.sum()
        idx = rng.integers(n) if total == 0 else rng.choice(n, p=closest / total)
        centres.append(X[idx])
        closest = np.minimum(closest, sq_dists(X, X[idx][None, :])[:, 0])
    return np.array(centres)


@dataclass
class KMeansResult:
    centres: Array
    labels: NDArray[np.int64]
    inertia: float
    history: list[float] = field(default_factory=list)


def kmeans(
    X: Array, k: int, seed: int = 0, n_init: int = 5, max_iter: int = 300, tol: float = 1e-10
) -> KMeansResult:
    """Run ``n_init`` seeded restarts and keep the lowest inertia (sum of squared distances)."""
    rng = np.random.default_rng(seed)
    best: KMeansResult | None = None
    for _ in range(n_init):
        centres = kmeans_plus_plus(X, k, rng)
        history: list[float] = []
        for _ in range(max_iter):
            d = sq_dists(X, centres)
            labels = d.argmin(1)
            history.append(float(d[np.arange(len(X)), labels].sum()))
            new = centres.copy()
            for j in range(k):
                members = X[labels == j]
                if len(members):  # an empty cluster keeps its old centre
                    new[j] = members.mean(0)
            shift = float(((new - centres) ** 2).sum())
            centres = new
            if shift <= tol:
                break
        d = sq_dists(X, centres)
        labels = d.argmin(1)
        result = KMeansResult(centres, labels, float(d.min(1).sum()), history)
        if best is None or result.inertia < best.inertia:
            best = result
    assert best is not None
    return best
