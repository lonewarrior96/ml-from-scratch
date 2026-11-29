import torch
from block import TransformerBlock
from torch import nn

D, H = 32, 4


def pair():
    ref = nn.TransformerEncoderLayer(
        D,
        H,
        dim_feedforward=4 * D,
        dropout=0.0,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    ).double()
    ours = TransformerBlock(D, H).double()
    ours.load_from_torch(ref)
    return ours, ref


def test_matches_torch_encoder_layer_with_causal_mask():
    ours, ref = pair()
    x = torch.randn(2, 7, D, dtype=torch.float64)
    mask = nn.Transformer.generate_square_subsequent_mask(7, dtype=torch.float64)
    torch.testing.assert_close(ours(x), ref(x, src_mask=mask, is_causal=True))


def test_parameter_gradients_match_torch():
    ours, ref = pair()
    x = torch.randn(2, 5, D, dtype=torch.float64)
    mask = nn.Transformer.generate_square_subsequent_mask(5, dtype=torch.float64)
    g = torch.randn(2, 5, D, dtype=torch.float64)
    ours(x).backward(g)
    ref(x, src_mask=mask, is_causal=True).backward(g)
    torch.testing.assert_close(ours.attn.qkv.weight.grad, ref.self_attn.in_proj_weight.grad)
    torch.testing.assert_close(ours.fc1.weight.grad, ref.linear1.weight.grad)
    torch.testing.assert_close(ours.ln1.weight.grad, ref.norm1.weight.grad)


def test_is_causal():
    ours, _ = pair()
    x = torch.randn(1, 8, D, dtype=torch.float64)
    y = x.clone()
    y[:, 5:] = torch.randn(1, 3, D, dtype=torch.float64)
    torch.testing.assert_close(ours(x)[:, :5], ours(y)[:, :5])


def test_gradient_finite_difference_on_input():
    ours, _ = pair()
    x = torch.randn(1, 3, D, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda z: ours(z).sum(), (x,), eps=1e-6, atol=1e-5)
