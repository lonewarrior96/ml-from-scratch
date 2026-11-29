# Cross-entropy with label smoothing

The standard classification loss on raw logits, with optional label smoothing and an
ignore index for padding.

**Maths.** With `p = softmax(z)` and smoothed target `q = (1 - eps) * one_hot(y) + eps / C`,
the loss per row is `-sum_c q_c log p_c`, averaged over kept rows. The gradient with respect to
the logits is simply `(p - q) / N_kept`.

**Shapes.** `logits (N, C)`, `targets (N,)` integer ids. Returns a scalar loss and a `(N, C)`
gradient.

**Pitfalls.**
- Compute `log p` with log-softmax, not `log(softmax)`, or confident wrong predictions give `inf`.
- Smoothing spreads `eps / C` over *all* classes, including the true one (PyTorch's convention).
- With an ignore index, divide by the number of kept rows, not by `N`.

Tests: loss and gradient against `torch.nn.functional.cross_entropy`, a hand-worked uniform
case, finite differences, and large logits.
