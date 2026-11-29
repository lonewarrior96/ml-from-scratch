# Learning-rate schedules

How the step size changes over training. Warmup avoids huge early updates while Adam's
statistics are still noisy; decay lets the model settle into a minimum.

**Maths.** Warmup: `lr = base * t / W` for `t < W`. Cosine: with `s = (t - W) / (T - W)`,
`lr = min + (base - min) * (1 + cos(pi * s)) / 2`. Linear: `lr = base * (T - t) / (T - W)`.
Inverse square root: `lr = base * min(t / W, sqrt(W / t))`.

**Shapes.** Scalars: step in, learning rate out. Pure functions, so they are easy to test and
to plot.

**Pitfalls.**
- Off-by-one: decide whether step 0 gets `0` or `base / W`; here it is `0`.
- Past `total_steps`, clamp to `min_lr`; letting cosine run on makes the rate rise again.
- PyTorch schedulers are stateful; call `scheduler.step()` after `optimizer.step()`.

Tests: endpoints and midpoint by hand, the cosine part against
`torch.optim.lr_scheduler.CosineAnnealingLR`, monotonicity, and the other two schedules by hand.
