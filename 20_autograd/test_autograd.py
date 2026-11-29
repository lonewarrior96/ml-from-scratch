import math

import pytest
import torch
from autograd import MLP, Value


def test_expression_matches_torch():
    a, b = Value(-1.5), Value(2.0)
    c = a * b + b**3 - (a / b).exp()
    d = (c.tanh() * a + c.relu() + (b + 3).log()) / (1 + a * a)
    e = d * d + d  # d is used twice: gradients must accumulate
    e.backward()

    ta = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
    tb = torch.tensor(2.0, dtype=torch.float64, requires_grad=True)
    tc = ta * tb + tb**3 - (ta / tb).exp()
    td = (tc.tanh() * ta + tc.relu() + (tb + 3).log()) / (1 + ta * ta)
    te = td * td + td
    te.backward()
    assert e.data == pytest.approx(te.item())
    assert a.grad == pytest.approx(ta.grad.item())
    assert b.grad == pytest.approx(tb.grad.item())


def test_hand_worked_product_rule():
    x = Value(3.0)
    y = x * x + 2 * x  # dy/dx = 2x + 2 = 8
    y.backward()
    assert x.grad == 8.0


def test_mlp_gradients_match_torch():
    net = MLP([3, 4, 4, 1], seed=1)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    loss = sum(((net(x)[0] - y) ** 2 for x, y in zip(xs, ys, strict=True)), Value(0.0))
    loss.backward()

    # Same network in torch, weights copied neuron by neuron.
    Ws, bs = [], []
    for layer in net.layers:
        Ws.append(
            torch.tensor(
                [[w.data for w in n.w] for n in layer], dtype=torch.float64, requires_grad=True
            )
        )
        bs.append(torch.tensor([n.b.data for n in layer], dtype=torch.float64, requires_grad=True))
    h = torch.tensor(xs, dtype=torch.float64)
    for i, (W, b) in enumerate(zip(Ws, bs, strict=True)):
        h = h @ W.T + b
        if i < len(Ws) - 1:
            h = torch.tanh(h)
    tloss = ((h[:, 0] - torch.tensor(ys, dtype=torch.float64)) ** 2).sum()
    tloss.backward()

    assert loss.data == pytest.approx(tloss.item())
    for layer, W, b in zip(net.layers, Ws, bs, strict=True):
        for j, n in enumerate(layer):
            for k, w in enumerate(n.w):
                assert w.grad == pytest.approx(W.grad[j, k].item(), abs=1e-12)
            assert n.b.grad == pytest.approx(b.grad[j].item(), abs=1e-12)


def test_finite_difference_on_mlp_parameter():
    net = MLP([2, 3, 1], seed=2)
    x = [0.7, -1.2]
    out = net(x)[0]
    out.backward()
    p = net.parameters()[4]
    eps, orig = 1e-6, p.data
    p.data = orig + eps
    up = net(x)[0].data
    p.data = orig - eps
    down = net(x)[0].data
    p.data = orig
    assert p.grad == pytest.approx((up - down) / (2 * eps), rel=1e-6)


def test_training_reduces_loss():
    net = MLP([3, 4, 4, 1], seed=0)
    xs = [[2.0, 3.0, -1.0], [3.0, -1.0, 0.5], [0.5, 1.0, 1.0], [1.0, 1.0, -1.0]]
    ys = [1.0, -1.0, -1.0, 1.0]
    losses = []
    for _ in range(60):
        loss = sum(((net(x)[0] - y) ** 2 for x, y in zip(xs, ys, strict=True)), Value(0.0))
        net.zero_grad()
        loss.backward()
        for p in net.parameters():
            p.data -= 0.05 * p.grad
        losses.append(loss.data)
    assert losses[-1] < 0.05 * losses[0]


def test_deep_chain_does_not_hit_recursion_limit():
    x = Value(0.5)
    y = x
    for _ in range(5000):
        y = y * 1.0
    y.backward()
    assert x.grad == 1.0 and math.isfinite(y.data)
