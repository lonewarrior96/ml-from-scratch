import numpy as np
import pytest
import torch
import torch.nn.functional as F
from conv2d import col2im, conv2d_backward, conv2d_forward, im2col

CASES = [
    dict(stride=1, padding=0, dilation=1),
    dict(stride=2, padding=1, dilation=1),
    dict(stride=1, padding=2, dilation=2),
    dict(stride=3, padding=1, dilation=1),
]


@pytest.mark.parametrize("kw", CASES)
def test_forward_and_backward_match_torch(kw):
    x = np.random.randn(2, 3, 9, 8)
    w = np.random.randn(4, 3, 3, 2)
    b = np.random.randn(4)
    y, cache = conv2d_forward(x, w, b, **kw)
    dy = np.random.randn(*y.shape)
    dx, dw, db = conv2d_backward(dy, cache)

    tx, tw, tb = (torch.tensor(a, requires_grad=True) for a in (x, w, b))
    ty = F.conv2d(tx, tw, tb, **kw)
    ty.backward(torch.tensor(dy))
    np.testing.assert_allclose(y, ty.detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(dw, tw.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(db, tb.grad.numpy(), atol=1e-10)


def test_hand_worked_sum_kernel():
    x = np.arange(9.0).reshape(1, 1, 3, 3)
    y, _ = conv2d_forward(x, np.ones((1, 1, 2, 2)))
    np.testing.assert_allclose(
        y[0, 0], [[0 + 1 + 3 + 4, 1 + 2 + 4 + 5], [3 + 4 + 6 + 7, 4 + 5 + 7 + 8]]
    )


def test_col2im_is_adjoint_of_im2col():
    # <im2col(x), c> == <x, col2im(c)> for any x, c: the defining property of the backward.
    x = np.random.randn(2, 2, 7, 6)
    cols = im2col(x, 3, 3, 2, 1, 1)
    c = np.random.randn(*cols.shape)
    assert np.sum(cols * c) == pytest.approx(np.sum(x * col2im(c, x.shape, 3, 3, 2, 1, 1)))


def test_finite_difference_weight_gradient():
    x = np.random.randn(1, 2, 5, 5)
    w = np.random.randn(2, 2, 3, 3)
    y, cache = conv2d_forward(x, w, padding=1)
    dy = np.random.randn(*y.shape)
    _, dw, _ = conv2d_backward(dy, cache)
    eps, idx = 1e-6, (1, 0, 2, 1)
    wp, wm = w.copy(), w.copy()
    wp[idx] += eps
    wm[idx] -= eps
    num = np.sum((conv2d_forward(x, wp, padding=1)[0] - conv2d_forward(x, wm, padding=1)[0]) * dy)
    assert dw[idx] == pytest.approx(num / (2 * eps), rel=1e-6)
