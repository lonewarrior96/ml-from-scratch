# Conv2d via im2col

A 2-D convolution rewritten as a single matrix multiply: unfold every receptive field into a
column (`im2col`), multiply by the flattened filters, fold gradients back (`col2im`).

**Maths.** `H_out = floor((H + 2p - d(k - 1) - 1) / s) + 1`. Forward:
`Y = W_flat @ cols + b` with `W_flat (F, C k_h k_w)`, `cols (C k_h k_w, H_out W_out)`.
Backward: `dW = dY @ cols^T`, `db = sum dY`, `dX = col2im(W_flat^T @ dY)`.

**Shapes.** `x (N, C, H, W)`, `w (F, C, k_h, k_w)`, `b (F,)`, `y (N, F, H_out, W_out)`.
Supports stride, zero padding and dilation (no groups).

**Pitfalls.**
- Deep-learning "convolution" is cross-correlation: the kernel is not flipped.
- `col2im` must *add* overlapping contributions, not overwrite them.
- `im2col` memory is `k_h k_w` times the input; fine for learning, wasteful in production.

Tests: forward and all three gradients against `F.conv2d` for four stride/padding/dilation
settings, a hand-worked case, the adjoint identity, and a finite-difference check.
