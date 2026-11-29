# Adam and AdamW

Adaptive optimisers: each weight gets its own step size from running averages of its gradient
and squared gradient. AdamW applies weight decay directly to the weights instead of folding
it into the gradient.

**Maths.** `m = b1 m + (1 - b1) g`, `v = b2 v + (1 - b2) g^2`,
`p -= lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)`.
Adam + L2: `g <- g + wd * p` first. AdamW: `p <- p * (1 - lr * wd)` first, `g` unchanged.

**Shapes.** A list of parameter arrays of any shape; state `m`, `v` match each parameter.

**Pitfalls.**
- Without bias correction the first steps are far too small (`m` and `v` start at 0).
- L2 inside Adam is *not* weight decay: the adaptive denominator rescales the penalty, so
  heavily updated weights barely decay. That is the whole point of AdamW.
- `eps` sits outside the square root in PyTorch; some libraries put it inside.

Tests: 25 steps on a non-quadratic function match `torch.optim.Adam` (with and without L2)
and `torch.optim.AdamW`; the first step equals `lr * sign(g)`; it minimises a bowl.
