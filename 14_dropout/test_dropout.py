import numpy as np
import pytest
import torch
from dropout import dropout_backward, dropout_forward


def rng():
    return np.random.default_rng(0)


def test_eval_mode_is_identity():
    x = np.random.randn(4, 5)
    y, mask = dropout_forward(x, 0.5, training=False, rng=rng())
    assert y is x and mask is None
    torch_eval = torch.nn.Dropout(0.5).eval()(torch.from_numpy(x)).numpy()
    np.testing.assert_array_equal(y, torch_eval)


@pytest.mark.parametrize("p", [0.1, 0.5, 0.8])
def test_drop_rate_and_expectation(p):
    x = np.ones((400, 500))
    y, _ = dropout_forward(x, p, training=True, rng=rng())
    assert np.mean(y == 0) == pytest.approx(p, abs=0.01)
    assert y.mean() == pytest.approx(1.0, abs=0.02)
    assert set(np.unique(y)) <= {0.0, 1.0 / (1.0 - p)}
    # Same statistics as torch.nn.Dropout (whose random numbers differ).
    t = torch.nn.Dropout(p).train()(torch.ones(400, 500, dtype=torch.float64)).numpy()
    assert np.mean(t == 0) == pytest.approx(np.mean(y == 0), abs=0.015)
    assert set(np.unique(t)) == set(np.unique(y))


def test_edge_probabilities():
    x = np.random.randn(3, 3)
    np.testing.assert_array_equal(dropout_forward(x, 0.0, True, rng())[0], x)
    np.testing.assert_array_equal(dropout_forward(x, 1.0, True, rng())[0], np.zeros_like(x))
    with pytest.raises(ValueError):
        dropout_forward(x, 1.5, True, rng())


def test_backward_uses_forward_mask_and_matches_finite_difference():
    x = np.random.randn(6, 7)
    y, mask = dropout_forward(x, 0.3, True, rng())
    dy = np.random.randn(6, 7)
    dx = dropout_backward(dy, mask)
    np.testing.assert_array_equal(dx == 0, y == 0)
    # With a fixed mask the layer is linear: f(x + e) - f(x - e) = 2 e * mask.
    eps = 1e-6
    num = ((x + eps) * mask - (x - eps) * mask) / (2 * eps) * dy
    np.testing.assert_allclose(dx, num, rtol=1e-6)


def test_same_seed_same_mask():
    x = np.ones((5, 5))
    a, _ = dropout_forward(x, 0.5, True, np.random.default_rng(7))
    b, _ = dropout_forward(x, 0.5, True, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)
