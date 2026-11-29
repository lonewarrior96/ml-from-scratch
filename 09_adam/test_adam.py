import numpy as np
import pytest
import torch
from adam import Adam, AdamW


def loss_and_grad(params):
    """A non-quadratic test function: sum(w^4) + sum(sin(b) * w[0])."""
    w, b = params
    return float((w**4).sum() + (np.sin(b) * w[0, 0]).sum()), [
        4 * w**3 + np.pad([[np.sin(b).sum()]], [(0, w.shape[0] - 1), (0, w.shape[1] - 1)]),
        np.cos(b) * w[0, 0],
    ]


def run_ours(cls, steps=25, **kw):
    params = [np.random.default_rng(0).normal(size=(3, 4)), np.linspace(-1, 1, 5)]
    opt = cls(params, **kw)
    for _ in range(steps):
        opt.step(loss_and_grad(params)[1])
    return params


def run_torch(cls, steps=25, **kw):
    w0 = np.random.default_rng(0).normal(size=(3, 4))
    w = torch.tensor(w0, requires_grad=True)
    b = torch.tensor(np.linspace(-1, 1, 5), requires_grad=True)
    opt = cls([w, b], **kw)
    for _ in range(steps):
        opt.zero_grad()
        ((w**4).sum() + (torch.sin(b) * w[0, 0]).sum()).backward()
        opt.step()
    return [w.detach().numpy(), b.detach().numpy()]


@pytest.mark.parametrize("wd", [0.0, 0.1])
def test_adam_matches_torch(wd):
    kw = dict(lr=0.05, betas=(0.8, 0.95), eps=1e-8, weight_decay=wd)
    for ours, ref in zip(run_ours(Adam, **kw), run_torch(torch.optim.Adam, **kw), strict=True):
        np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_adamw_matches_torch():
    kw = dict(lr=0.05, weight_decay=0.3)
    for ours, ref in zip(run_ours(AdamW, **kw), run_torch(torch.optim.AdamW, **kw), strict=True):
        np.testing.assert_allclose(ours, ref, atol=1e-10)


def test_adam_and_adamw_differ_when_decay_is_on():
    a = run_ours(Adam, lr=0.05, weight_decay=0.3)
    b = run_ours(AdamW, lr=0.05, weight_decay=0.3)
    assert not np.allclose(a[0], b[0])


def test_first_step_moves_each_weight_by_lr():
    # Bias correction makes the first update exactly lr * sign(g) (up to eps).
    p = [np.array([1.0, -2.0, 3.0])]
    Adam(p, lr=0.1, eps=0.0).step([np.array([5.0, -0.01, 2.0])])
    np.testing.assert_allclose(p[0], [0.9, -1.9, 2.9])


def test_minimises_a_bowl():
    p = [np.array([3.0, -4.0])]
    opt = Adam(p, lr=0.1)
    for _ in range(500):
        opt.step([2 * p[0]])
    assert np.linalg.norm(p[0]) < 1e-2
