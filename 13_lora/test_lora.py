import pytest
import torch
from lora import LoRALinear
from torch import nn


def make(r=4):
    base = nn.Linear(10, 6).double()
    return LoRALinear(base, r=r, alpha=8.0), base.weight.detach().clone()


def train_a_little(layer, steps=5):
    opt = torch.optim.SGD([p for p in layer.parameters() if p.requires_grad], lr=0.1)
    for _ in range(steps):
        x = torch.randn(8, 10, dtype=torch.float64)
        loss = (layer(x) - 1.0).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def test_starts_equal_to_base_layer():
    layer, _ = make()
    x = torch.randn(3, 10, dtype=torch.float64)
    torch.testing.assert_close(layer(x), layer.base(x))


def test_only_low_rank_factors_train():
    layer, w0 = make()
    train_a_little(layer)
    trainable = {n for n, p in layer.named_parameters() if p.requires_grad}
    assert trainable == {"lora_a", "lora_b"}
    torch.testing.assert_close(layer.base.weight, w0)
    assert layer.lora_b.abs().sum() > 0


def test_merged_equals_unmerged_and_unmerge_restores():
    layer, w0 = make()
    train_a_little(layer)
    x = torch.randn(5, 10, dtype=torch.float64)
    before = layer(x)
    layer.merge()
    torch.testing.assert_close(layer(x), before)
    torch.testing.assert_close(layer(x), layer.base(x))  # update now lives in W
    layer.merge()  # idempotent
    torch.testing.assert_close(layer(x), before)
    layer.unmerge()
    torch.testing.assert_close(layer.base.weight, w0)
    torch.testing.assert_close(layer(x), before)


def test_update_has_requested_rank():
    layer, _ = make(r=2)
    with torch.no_grad():
        layer.lora_b.normal_()
    assert torch.linalg.matrix_rank(layer.delta_weight()) == 2


def test_matches_explicit_formula_and_gradcheck():
    layer, _ = make()
    with torch.no_grad():
        layer.lora_b.normal_()
    x = torch.randn(4, 10, dtype=torch.float64, requires_grad=True)
    w = layer.base.weight + 2.0 * layer.lora_b @ layer.lora_a  # alpha / r = 8 / 4
    torch.testing.assert_close(layer(x), x @ w.T + layer.base.bias)
    assert torch.autograd.gradcheck(layer, (x,))


def test_rejects_zero_rank():
    with pytest.raises(ValueError):
        LoRALinear(nn.Linear(3, 3), r=0)
