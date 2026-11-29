import numpy as np
import pytest
from kmeans import kmeans, kmeans_plus_plus
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score


def test_recovers_well_separated_blobs():
    X, y = make_blobs(n_samples=300, centers=4, cluster_std=0.5, random_state=0)
    res = kmeans(X, 4, seed=0)
    assert adjusted_rand_score(y, res.labels) == 1.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_inertia_close_to_sklearn(seed):
    X, _ = make_blobs(n_samples=400, centers=6, cluster_std=1.5, random_state=seed)
    ours = kmeans(X, 6, seed=seed, n_init=10)
    ref = KMeans(6, n_init=10, random_state=seed).fit(X)
    assert ours.inertia <= ref.inertia_ * 1.01


def test_lloyd_never_increases_inertia():
    X, _ = make_blobs(n_samples=300, centers=5, cluster_std=2.0, random_state=3)
    hist = kmeans(X, 5, seed=0, n_init=1).history
    assert all(b <= a + 1e-9 for a, b in zip(hist, hist[1:], strict=False))


def test_plus_plus_prefers_far_points():
    # 99 points at the origin and 1 far away: once a centre is at the origin, D^2 sampling
    # must pick the far point next with probability 1.
    X = np.vstack([np.zeros((99, 2)), [[100.0, 100.0]]])
    for s in range(20):
        c = kmeans_plus_plus(X, 2, np.random.default_rng(s))
        assert {tuple(r) for r in c} == {(0.0, 0.0), (100.0, 100.0)}


def test_centres_are_cluster_means():
    X, _ = make_blobs(n_samples=200, centers=3, random_state=1)
    res = kmeans(X, 3)
    for j in range(3):
        np.testing.assert_allclose(res.centres[j], X[res.labels == j].mean(0), atol=1e-9)
