import numpy as np
import torch
import torch.nn.functional as F
from norms import layernorm_backward, layernorm_forward, rmsnorm_backward, rmsnorm_forward


def setup(shape=(2, 3, 8)):
    x = np.random.randn(*shape) * 2 + 0.5
    d = shape[-1]
    return x, np.random.randn(d), np.random.randn(d), np.random.randn(*shape)


def test_layernorm_matches_torch_forward_and_backward():
    x, gamma, beta, dy = setup()
    y, cache = layernorm_forward(x, gamma, beta, eps=1e-5)
    dx, dgamma, dbeta = layernorm_backward(dy, cache)

    tx, tg, tb = (torch.tensor(a, requires_grad=True) for a in (x, gamma, beta))
    ty = F.layer_norm(tx, (x.shape[-1],), tg, tb, eps=1e-5)
    ty.backward(torch.tensor(dy))
    np.testing.assert_allclose(y, ty.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(dgamma, tg.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(dbeta, tb.grad.numpy(), atol=1e-10)


def test_rmsnorm_matches_torch_forward_and_backward():
    x, gamma, _, dy = setup()
    y, cache = rmsnorm_forward(x, gamma, eps=1e-6)
    dx, dgamma = rmsnorm_backward(dy, cache)

    tx, tg = (torch.tensor(a, requires_grad=True) for a in (x, gamma))
    ty = F.rms_norm(tx, (x.shape[-1],), tg, eps=1e-6)
    ty.backward(torch.tensor(dy))
    np.testing.assert_allclose(y, ty.detach().numpy(), atol=1e-12)
    np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(dgamma, tg.grad.numpy(), atol=1e-10)


def test_layernorm_output_statistics():
    x, _, _, _ = setup((5, 16))
    y, _ = layernorm_forward(x, np.ones(16), np.zeros(16))
    np.testing.assert_allclose(y.mean(-1), 0, atol=1e-12)
    np.testing.assert_allclose(y.var(-1), 1, atol=1e-4)


def test_rmsnorm_hand_worked():
    # x = [3, 4]: mean square = 12.5, so y = x / sqrt(12.5).
    y, _ = rmsnorm_forward(np.array([[3.0, 4.0]]), np.ones(2), eps=0.0)
    np.testing.assert_allclose(y, [[3 / np.sqrt(12.5), 4 / np.sqrt(12.5)]])


def test_finite_difference_dx():
    x, gamma, beta, dy = setup((2, 6))
    eps = 1e-6

    def numeric(f):
        g = np.zeros_like(x)
        for i in np.ndindex(*x.shape):
            xp, xm = x.copy(), x.copy()
            xp[i] += eps
            xm[i] -= eps
            g[i] = ((f(xp) - f(xm)) * dy).sum() / (2 * eps)
        return g

    _, ln_cache = layernorm_forward(x, gamma, beta)
    np.testing.assert_allclose(
        layernorm_backward(dy, ln_cache)[0],
        numeric(lambda z: layernorm_forward(z, gamma, beta)[0]),
        atol=1e-6,
    )
    _, rms_cache = rmsnorm_forward(x, gamma)
    np.testing.assert_allclose(
        rmsnorm_backward(dy, rms_cache)[0],
        numeric(lambda z: rmsnorm_forward(z, gamma)[0]),
        atol=1e-6,
    )
