import pytest
import torch
from schedules import inverse_sqrt, warmup_cosine, warmup_linear


def test_cosine_endpoints_and_midpoint():
    kw = dict(base_lr=1.0, warmup_steps=10, total_steps=110, min_lr=0.1)
    assert warmup_cosine(0, **kw) == 0.0
    assert warmup_cosine(5, **kw) == pytest.approx(0.5)
    assert warmup_cosine(10, **kw) == pytest.approx(1.0)
    assert warmup_cosine(60, **kw) == pytest.approx(0.55)  # halfway: (1.0 + 0.1) / 2
    assert warmup_cosine(110, **kw) == pytest.approx(0.1)
    assert warmup_cosine(500, **kw) == pytest.approx(0.1)


def test_cosine_decay_matches_torch_cosine_annealing():
    warmup, total, base, eta_min = 5, 45, 0.3, 0.01
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=base)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total - warmup, eta_min=eta_min)
    for i in range(total - warmup):
        ours = warmup_cosine(warmup + i, base, warmup, total, eta_min)
        assert ours == pytest.approx(sched.get_last_lr()[0], rel=1e-9, abs=1e-12)
        opt.step()
        sched.step()


def test_cosine_is_monotone_after_warmup():
    lrs = [warmup_cosine(s, 1.0, 20, 200) for s in range(201)]
    assert all(a <= b for a, b in zip(lrs[:20], lrs[1:21], strict=True))
    assert all(a >= b for a, b in zip(lrs[20:], lrs[21:], strict=False))


def test_warmup_linear_hand_worked():
    assert warmup_linear(2, 1.0, 4, 12) == pytest.approx(0.5)
    assert warmup_linear(8, 1.0, 4, 12) == pytest.approx(0.5)
    assert warmup_linear(12, 1.0, 4, 12) == 0.0
    assert warmup_linear(20, 1.0, 4, 12) == 0.0


def test_inverse_sqrt_peaks_at_warmup():
    assert inverse_sqrt(100, 1.0, 100) == pytest.approx(1.0)
    assert inverse_sqrt(400, 1.0, 100) == pytest.approx(0.5)
    assert inverse_sqrt(50, 1.0, 100) == pytest.approx(0.5)
