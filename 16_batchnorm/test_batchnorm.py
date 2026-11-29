import numpy as np
import pytest
import torch
from batchnorm import BatchNorm
from torch import nn


def pair(c, ndim):
    ref = (nn.BatchNorm1d if ndim == 2 else nn.BatchNorm2d)(c, momentum=0.1).double()
    ours = BatchNorm(c, momentum=0.1)
    g, b = np.random.randn(c), np.random.randn(c)
    ours.gamma, ours.beta = g.copy(), b.copy()
    with torch.no_grad():
        ref.weight.copy_(torch.from_numpy(g))
        ref.bias.copy_(torch.from_numpy(b))
    return ours, ref


@pytest.mark.parametrize("shape", [(16, 5), (4, 3, 6, 5)])
def test_training_forward_backward_and_running_stats_match_torch(shape):
    ours, ref = pair(shape[1], len(shape))
    for _ in range(3):  # several batches so running statistics accumulate
        x = np.random.randn(*shape) * 3 + 1
        dy = np.random.randn(*shape)
        y = ours.forward(x)
        dx, dgamma, dbeta = ours.backward(dy)
        tx = torch.tensor(x, requires_grad=True)
        ty = ref(tx)
        ref.zero_grad()
        ty.backward(torch.from_numpy(dy))
        np.testing.assert_allclose(y, ty.detach().numpy(), atol=1e-10)
        np.testing.assert_allclose(dx, tx.grad.numpy(), atol=1e-10)
        np.testing.assert_allclose(dgamma, ref.weight.grad.numpy(), atol=1e-10)
        np.testing.assert_allclose(dbeta, ref.bias.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(ours.running_mean, ref.running_mean.numpy(), atol=1e-12)
    np.testing.assert_allclose(ours.running_var, ref.running_var.numpy(), atol=1e-12)


def test_eval_uses_running_statistics_like_torch():
    ours, ref = pair(4, 4)
    for _ in range(5):
        x = np.random.randn(8, 4, 3, 3) * 2
        ours.forward(x)
        ref(torch.from_numpy(x))
    ours.training = False
    ref.eval()
    x = np.random.randn(2, 4, 3, 3)
    dy = np.random.randn(*x.shape)
    tx = torch.tensor(x, requires_grad=True)
    ty = ref(tx)
    ty.backward(torch.from_numpy(dy))
    np.testing.assert_allclose(ours.forward(x), ty.detach().numpy(), atol=1e-10)
    np.testing.assert_allclose(ours.backward(dy)[0], tx.grad.numpy(), atol=1e-10)


def test_eval_output_does_not_depend_on_the_batch():
    bn = BatchNorm(3)
    bn.forward(np.random.randn(10, 3))
    bn.training = False
    x = np.random.randn(5, 3)
    np.testing.assert_allclose(bn.forward(x)[:1], bn.forward(x[:1]))


def test_train_output_is_normalised_per_channel():
    bn = BatchNorm(3)
    y = bn.forward(np.random.randn(50, 3) * 7 + 4)
    np.testing.assert_allclose(y.mean(0), 0, atol=1e-12)
    np.testing.assert_allclose(y.var(0), 1, atol=1e-5)
