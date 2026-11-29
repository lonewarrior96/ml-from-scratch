# Multi-head attention

Runs several attention "heads" in parallel on lower-dimensional projections, so each head can
attend to different things, then mixes their outputs.

**Maths.** `head_h = Attention(X W_q^h, X W_k^h, X W_v^h)`,
`MHA(X) = concat(head_1, ..., head_H) W_o`. Each head works in `D_h = E / H` dimensions, so
the cost is about the same as one full-width head.

**Shapes.** `query (B, Lq, E)`, `key/value (B, Lk, E)`; internally `(B, H, L, D_h)`.
Output `(B, Lq, E)`; weights `(B, Lq, Lk)` averaged over heads.

**Pitfalls.**
- Split heads with `view(B, L, H, D_h).transpose(1, 2)`, not `view(B, H, L, D_h)`, which
  scrambles tokens and features.
- Scale by `sqrt(D_h)`, the per-head size, not `sqrt(E)`.
- `nn.MultiheadAttention` packs Q, K, V into one `in_proj_weight` and its masks use
  `True` = ignore.

Tests: weights copied from `nn.MultiheadAttention`; self-, cross- (with padding) and causal
attention match, input and weight gradients match, and future tokens do not leak.
