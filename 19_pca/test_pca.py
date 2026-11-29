import numpy as np
from pca import PCA
from sklearn.decomposition import PCA as SkPCA


def correlated_data(n=200, d=6):
    rng = np.random.default_rng(0)
    latent = rng.normal(size=(n, 3)) * [5.0, 2.0, 0.5]
    return latent @ rng.normal(size=(3, d)) + rng.normal(scale=0.1, size=(n, d)) + 3.0


def align_signs(a, b):
    """Flip rows of a to agree in sign with b (eigenvectors are defined up to sign)."""
    return a * np.sign((a * b).sum(axis=1, keepdims=True))


def test_matches_sklearn():
    X = correlated_data()
    ours = PCA(3).fit(X)
    ref = SkPCA(3, svd_solver="full").fit(X)
    np.testing.assert_allclose(ours.explained_variance_, ref.explained_variance_, rtol=1e-10)
    np.testing.assert_allclose(
        ours.explained_variance_ratio_, ref.explained_variance_ratio_, rtol=1e-10
    )
    np.testing.assert_allclose(ours.singular_values_, ref.singular_values_, rtol=1e-10)
    np.testing.assert_allclose(align_signs(ours.components_, ref.components_), ref.components_,
                               atol=1e-10)
    Z, Zr = ours.transform(X), ref.transform(X)
    np.testing.assert_allclose(np.abs(Z), np.abs(Zr), atol=1e-8)


def test_components_are_orthonormal_and_scores_uncorrelated():
    X = correlated_data()
    p = PCA(4).fit(X)
    np.testing.assert_allclose(p.components_ @ p.components_.T, np.eye(4), atol=1e-12)
    cov = np.cov(p.transform(X), rowvar=False)
    np.testing.assert_allclose(cov, np.diag(p.explained_variance_), atol=1e-9)


def test_full_rank_reconstruction_is_exact_and_truncation_error_is_tail_variance():
    X = correlated_data()
    full = PCA(6).fit(X)
    np.testing.assert_allclose(full.inverse_transform(full.transform(X)), X, atol=1e-10)
    two = PCA(2).fit(X)
    err = ((X - two.inverse_transform(two.transform(X))) ** 2).sum() / (len(X) - 1)
    np.testing.assert_allclose(err, full.explained_variance_[2:].sum(), rtol=1e-10)


def test_hand_worked_line():
    # Points on the line y = x: one component (1, 1) / sqrt(2) explains everything.
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    p = PCA(1).fit(X)
    np.testing.assert_allclose(p.components_, [[1 / np.sqrt(2), 1 / np.sqrt(2)]])
    np.testing.assert_allclose(p.explained_variance_ratio_, [1.0])
