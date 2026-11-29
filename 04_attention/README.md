# Scaled dot-product attention

The core of every transformer: each query takes a weighted average of the values, weighted
by how well it matches each key.

**Maths.** `Attention(Q, K, V) = softmax(Q K^T / sqrt(d) + M) V`, where `M` is 0 where
attention is allowed and `-inf` where it is not. Dividing by `sqrt(d)` keeps the score variance
near 1 so the softmax does not saturate.

**Shapes.** `q (..., Lq, D)`, `k (..., Lk, D)`, `v (..., Lk, Dv)`, mask broadcastable to
`(..., Lq, Lk)` with `True` = allowed. Output `(..., Lq, Dv)`.

**Pitfalls.**
- Mask conventions differ: here and in `F.scaled_dot_product_attention`, `True` means *keep*;
  in `nn.MultiheadAttention`, `True` means *hide*.
- A row with every key masked gives `0/0 = nan`; this implementation returns zeros.
- With a KV cache, the causal mask is offset: query `i` is at absolute position `Lk - Lq + i`.

Tests: against `F.scaled_dot_product_attention` (no mask, causal, padding), cached-key causal
mask, hand-worked cases, and the fully masked row.
