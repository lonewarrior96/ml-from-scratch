"""Multi-head attention written with plain tensor ops (no nn.MultiheadAttention inside)."""

import math

import torch
from torch import Tensor, nn


class MultiHeadAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, bias: bool = True) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        self.embed_dim, self.num_heads = embed_dim, num_heads
        self.head_dim = embed_dim // num_heads
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

    def _split(self, x: Tensor) -> Tensor:
        b, length, _ = x.shape  # (B, L, E) -> (B, H, L, Dh)
        return x.view(b, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        key_keep: Tensor | None = None,
        causal: bool = False,
    ) -> tuple[Tensor, Tensor]:
        """query (B, Lq, E), key/value (B, Lk, E). ``key_keep`` (B, Lk) is True for real
        tokens. Returns output (B, Lq, E) and head-averaged weights (B, Lq, Lk)."""
        q = self._split(self.q_proj(query))
        k = self._split(self.k_proj(key))
        v = self._split(self.v_proj(value))

        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)  # (B, H, Lq, Lk)
        lq, lk = scores.shape[-2:]
        allowed = torch.ones(lq, lk, dtype=torch.bool, device=scores.device)
        if causal:
            allowed = torch.tril(allowed, diagonal=lk - lq)
        allowed = allowed.expand_as(scores)
        if key_keep is not None:
            allowed = allowed & key_keep[:, None, None, :]
        scores = scores.masked_fill(~allowed, float("-inf"))
        weights = torch.softmax(scores, dim=-1)

        out = (weights @ v).transpose(1, 2).reshape(query.shape[0], lq, self.embed_dim)
        return self.out_proj(out), weights.mean(dim=1)

    @torch.no_grad()
    def load_from_torch(self, ref: nn.MultiheadAttention) -> None:
        """Copy weights from ``nn.MultiheadAttention`` (packed in_proj) for comparison."""
        wq, wk, wv = ref.in_proj_weight.chunk(3, dim=0)
        for lin, w in zip((self.q_proj, self.k_proj, self.v_proj), (wq, wk, wv), strict=True):
            lin.weight.copy_(w)
        if ref.in_proj_bias is not None:
            bq, bk, bv = ref.in_proj_bias.chunk(3)
            for lin, b in zip((self.q_proj, self.k_proj, self.v_proj), (bq, bk, bv), strict=True):
                lin.bias.copy_(b)
        self.out_proj.weight.copy_(ref.out_proj.weight)
        if ref.out_proj.bias is not None:
            self.out_proj.bias.copy_(ref.out_proj.bias)
