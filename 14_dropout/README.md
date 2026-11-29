# Dropout

Regularisation by randomly zeroing activations during training, so units cannot rely on
each other. At inference the layer does nothing.

**Maths.** Inverted dropout: `mask_i ~ Bernoulli(1 - p) / (1 - p)`, `y = x * mask`, so
`E[y] = x`. Backward: `dx = dy * mask`, the same mask. Eval: `y = x`.

**Shapes.** Any shape; the mask has the input's shape.

**Pitfalls.**
- Scale during training (inverted dropout), not at test time; otherwise eval needs `* (1 - p)`.
- `p` is the probability of *dropping*, not keeping (PyTorch convention; old Keras differed).
- Forgetting `model.eval()` leaves dropout on and makes evaluation noisy.
- The backward pass must reuse the forward mask, not draw a new one.

Tests: eval is the identity (like `nn.Dropout().eval()`), drop rate and mean match `p` and
`nn.Dropout` statistics, `p = 0` and `p = 1`, backward reuses the mask, and seeding.
