"""A pre-norm causal transformer block from basic tensor ops."""

import math

import torch
from torch import Tensor, nn


class CausalSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.heads, self.head_dim).transpose(1, 2) for z in (q, k, v))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        future = torch.triu(torch.ones(t, t, dtype=torch.bool, device=x.device), diagonal=1)
        weights = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
        return self.proj((weights @ v).transpose(1, 2).reshape(b, t, d))


class TransformerBlock(nn.Module):
    """x = x + Attn(LN(x)); x = x + MLP(LN(x)), with a GELU MLP of width ``mlp_ratio * dim``."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4) -> None:
        super().__init__()
        if dim % heads:
            raise ValueError("dim must be divisible by heads")
        self.ln1 = nn.LayerNorm(dim)
        self.attn = CausalSelfAttention(dim, heads)
        self.ln2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_ratio * dim)
        self.fc2 = nn.Linear(mlp_ratio * dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.fc2(torch.nn.functional.gelu(self.fc1(self.ln2(x))))

    @torch.no_grad()
    def load_from_torch(self, ref: nn.TransformerEncoderLayer) -> None:
        """Copy weights from a norm-first ``nn.TransformerEncoderLayer``."""
        pairs = [
            (self.ln1, ref.norm1),
            (self.ln2, ref.norm2),
            (self.fc1, ref.linear1),
            (self.fc2, ref.linear2),
            (self.attn.proj, ref.self_attn.out_proj),
        ]
        for ours, theirs in pairs:
            ours.load_state_dict(theirs.state_dict())
        self.attn.qkv.weight.copy_(ref.self_attn.in_proj_weight)
        self.attn.qkv.bias.copy_(ref.self_attn.in_proj_bias)
