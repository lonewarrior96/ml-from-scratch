import pytest
import torch
from mha import MultiHeadAttention
from torch import nn

E, H = 16, 4


def pair():
    ref = nn.MultiheadAttention(E, H, batch_first=True).double()
    ours = MultiHeadAttention(E, H).double()
    ours.load_from_torch(ref)
    return ours, ref


def test_self_attention_matches_torch():
    ours, ref = pair()
    x = torch.randn(2, 5, E, dtype=torch.float64)
    out, w = ours(x, x, x)
    ref_out, ref_w = ref(x, x, x)
    torch.testing.assert_close(out, ref_out)
    torch.testing.assert_close(w, ref_w)


def test_cross_attention_with_padding_matches_torch():
    ours, ref = pair()
    q = torch.randn(2, 3, E, dtype=torch.float64)
    kv = torch.randn(2, 6, E, dtype=torch.float64)
    keep = torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]], dtype=torch.bool)
    out, _ = ours(q, kv, kv, key_keep=keep)
    ref_out, _ = ref(q, kv, kv, key_padding_mask=~keep)  # torch: True = ignore
    torch.testing.assert_close(out, ref_out)


def test_causal_matches_torch_and_gradients_agree():
    ours, ref = pair()
    x1 = torch.randn(2, 5, E, dtype=torch.float64, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    torch_mask = torch.triu(torch.ones(5, 5, dtype=torch.bool), diagonal=1)
    out, _ = ours(x1, x1, x1, causal=True)
    ref_out, _ = ref(x2, x2, x2, attn_mask=torch_mask)
    torch.testing.assert_close(out, ref_out)
    g = torch.randn_like(out)
    out.backward(g)
    ref_out.backward(g)
    torch.testing.assert_close(x1.grad, x2.grad)
    torch.testing.assert_close(ours.out_proj.weight.grad, ref.out_proj.weight.grad)


def test_causal_output_ignores_future_tokens():
    ours, _ = pair()
    x = torch.randn(1, 6, E, dtype=torch.float64)
    y = x.clone()
    y[:, 4:] += 10.0
    a, _ = ours(x, x, x, causal=True)
    b, _ = ours(y, y, y, causal=True)
    torch.testing.assert_close(a[:, :4], b[:, :4])


def test_rejects_bad_head_count():
    with pytest.raises(ValueError):
        MultiHeadAttention(10, 3)
