# Causal transformer block (pre-norm)

One layer of a GPT-style decoder: causal self-attention then a feed-forward MLP, each wrapped
in a residual connection with LayerNorm applied first.

**Maths.** `h = x + Attn(LN_1(x))`, `y = h + W_2 GELU(W_1 LN_2(h))`. Pre-norm keeps the
residual path an identity, which is why deep stacks train without warmup tricks.

**Shapes.** `x (B, T, D)` to `y (B, T, D)`; MLP hidden size `4D`; `H` heads of size `D / H`.

**Pitfalls.**
- Pre-norm vs post-norm (`LN(x + Attn(x))`) are different models; match the one you load.
- The final LayerNorm of a GPT lives after the *last* block, not inside each block.
- The causal mask must be applied before the softmax, not to the weights after it.

Tests: weights copied from `nn.TransformerEncoderLayer(norm_first=True, activation="gelu")`
with a causal mask; outputs and parameter gradients match, the block is causal, and
`torch.autograd.gradcheck` passes (finite differences).
