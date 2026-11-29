import numpy as np
import torch
from softmax import log_softmax, log_softmax_backward, softmax, softmax_backward


def numerical_vjp(f, x, dy, eps=1e-6):
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        xp, xm = x.copy(), x.copy()
        xp[i] += eps
        xm[i] -= eps
        grad[i] = np.sum((f(xp) - f(xm)) * dy) / (2 * eps)
    return grad


def test_matches_torch_on_random_input():
    x = np.random.randn(4, 7, 5)
    for axis in (0, 1, -1):
        ref = torch.softmax(torch.from_numpy(x), dim=axis).numpy()
        np.testing.assert_allclose(softmax(x, axis), ref, atol=1e-12)
        ref_log = torch.log_softmax(torch.from_numpy(x), dim=axis).numpy()
        np.testing.assert_allclose(log_softmax(x, axis), ref_log, atol=1e-12)


def test_hand_worked_example():
    # softmax([0, ln 2, ln 3]) = [1, 2, 3] / 6
    x = np.log(np.array([1.0, 2.0, 3.0]))
    np.testing.assert_allclose(softmax(x), [1 / 6, 2 / 6, 3 / 6], atol=1e-12)


def test_stable_for_huge_logits():
    x = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -1000.0, -1e6]])
    y = softmax(x)
    assert np.all(np.isfinite(y))
    np.testing.assert_allclose(y[0], softmax(np.array([0.0, 1.0, 2.0])), atol=1e-12)
    ly = log_softmax(x)
    assert np.all(np.isfinite(ly))
    np.testing.assert_allclose(ly[1, 2], -1e6 + 1000 - np.log(2), rtol=1e-12)


def test_shift_invariance_and_sum_to_one():
    x = np.random.randn(3, 6)
    np.testing.assert_allclose(softmax(x), softmax(x + 123.4), atol=1e-12)
    np.testing.assert_allclose(softmax(x).sum(-1), 1.0, atol=1e-12)


def test_softmax_backward_finite_difference():
    x = np.random.randn(3, 5)
    dy = np.random.randn(3, 5)
    analytic = softmax_backward(softmax(x), dy)
    np.testing.assert_allclose(analytic, numerical_vjp(softmax, x, dy), atol=1e-7)


def test_log_softmax_backward_finite_difference():
    x = np.random.randn(3, 5)
    dy = np.random.randn(3, 5)
    analytic = log_softmax_backward(log_softmax(x), dy)
    np.testing.assert_allclose(analytic, numerical_vjp(log_softmax, x, dy), atol=1e-7)
