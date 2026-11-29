# Batch normalisation

Normalises each channel with statistics of the current mini-batch during training, and with
running averages of those statistics at inference.

**Maths.** Train: `x_hat = (x - mean_B) / sqrt(var_B + eps)`, `y = gamma x_hat + beta`;
`running = (1 - m) running + m * stat`, with the *unbiased* variance in the running estimate.
Backward (train): `dx = inv_std * (g - mean(g) - x_hat mean(g x_hat))`, `g = dy gamma`.
Eval: statistics are constants, so `dx = g * inv_std`.

**Shapes.** `x (N, C)` or `(N, C, H, W)`; statistics per channel over `N` (and `H, W`).
`gamma, beta, running_mean, running_var (C,)`.

**Pitfalls.**
- Normalise with the biased variance but store the unbiased one, as PyTorch does.
- PyTorch's `momentum` weights the *new* value (0.1); Keras's weights the old one (0.99).
- Batch size 1 in training gives zero variance; per-batch statistics are noisy for small `N`.
- Forgetting eval mode makes predictions depend on the other samples in the batch.

Tests: training forward, gradients and running statistics over several batches against
`nn.BatchNorm1d` / `nn.BatchNorm2d`; eval forward and backward; batch independence in eval.
