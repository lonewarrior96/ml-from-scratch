# LayerNorm and RMSNorm

Per-token normalisation over the feature axis, as used in transformers. Forward and a
hand-derived backward pass, no autograd.

**Maths.** LayerNorm: `x_hat = (x - mean) / sqrt(var + eps)`, `y = gamma * x_hat + beta`;
`dx = inv_std * (g - mean(g) - x_hat * mean(g * x_hat))` with `g = dy * gamma`.
RMSNorm drops the mean and bias: `y = gamma * x / sqrt(mean(x^2) + eps)`;
`dx = inv_rms * (g - x_hat * mean(g * x_hat))`.

**Shapes.** `x (..., D)`, `gamma, beta (D,)`. Statistics are per row over `D`; parameter
gradients are summed over every leading axis.

**Pitfalls.**
- Use the biased variance (divide by `D`), not `D - 1`.
- `eps` goes inside the square root.
- Forgetting the two mean terms in `dx` gives a gradient that looks plausible but is wrong.

Tests: forward and all gradients against `F.layer_norm` / `F.rms_norm` autograd, output
statistics, a hand-worked RMSNorm case, and finite differences.
