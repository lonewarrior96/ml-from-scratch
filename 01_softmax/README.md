# Softmax and log-softmax

Turns a vector of scores (logits) into a probability distribution, and its log, without
overflow.

**Maths.** `softmax(x)_i = exp(x_i - m) / sum_j exp(x_j - m)` with `m = max(x)`; the shift
cancels out. `log_softmax(x) = x - logsumexp(x)`, where `logsumexp(x) = m + log sum exp(x - m)`.
Backward: `dx = y * (dy - sum(dy * y))` for softmax, `dx = dy - softmax(x) * sum(dy)` for log-softmax.

**Shapes.** Any shape; the reduction runs along `axis` (default last). Output has the input's shape.

**Pitfalls.**
- Without the max shift, `exp(1000)` is `inf` and the result is `nan`.
- `np.log(softmax(x))` underflows to `-inf` for very negative logits; use `log_softmax`.
- `keepdims=True` matters: without it the broadcast divides along the wrong axis.

Tests: against `torch.softmax` / `torch.log_softmax`, a hand-worked case, huge logits, and
finite-difference gradients.
