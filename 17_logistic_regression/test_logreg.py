import numpy as np
import pytest
from logreg import LogisticRegression, objective, sigmoid
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression as SkLogisticRegression


def data(n=200, d=5, seed=0):
    return make_classification(
        n_samples=n, n_features=d, n_informative=3, n_redundant=0, flip_y=0.1, random_state=seed
    )


@pytest.mark.parametrize("C", [0.01, 1.0, 100.0])
def test_coefficients_match_sklearn(C):
    X, y = data()
    ours = LogisticRegression(C=C).fit(X, y)
    ref = SkLogisticRegression(C=C, tol=1e-12, max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_[0], rtol=1e-4, atol=1e-6)
    assert ours.intercept_ == pytest.approx(ref.intercept_[0], rel=1e-4, abs=1e-6)
    np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-6)
    np.testing.assert_array_equal(ours.predict(X), ref.predict(X))


def test_gradient_is_zero_at_solution_and_matches_finite_difference():
    X, y = data(n=60, d=3)
    model = LogisticRegression(C=0.5).fit(X, y)
    _, gw, gb = objective(model.coef_, model.intercept_, X, y, 0.5)
    assert np.max(np.abs(gw)) < 1e-8 and abs(gb) < 1e-8

    w, b, eps = np.random.randn(3), 0.3, 1e-6
    _, gw, gb = objective(w, b, X, y, 0.5)
    for i in range(3):
        e = np.eye(3)[i] * eps
        num = (objective(w + e, b, X, y, 0.5)[0] - objective(w - e, b, X, y, 0.5)[0]) / (2 * eps)
        assert gw[i] == pytest.approx(num, rel=1e-6)
    num_b = (objective(w, b + eps, X, y, 0.5)[0] - objective(w, b - eps, X, y, 0.5)[0]) / (2 * eps)
    assert gb == pytest.approx(num_b, rel=1e-6)


def test_stronger_penalty_shrinks_weights():
    X, y = data()
    norms = [np.linalg.norm(LogisticRegression(C=c).fit(X, y).coef_) for c in (0.001, 0.1, 10)]
    assert norms[0] < norms[1] < norms[2]


def test_sigmoid_is_stable():
    z = np.array([-1000.0, 0.0, 1000.0])
    np.testing.assert_allclose(sigmoid(z), [0.0, 0.5, 1.0])
