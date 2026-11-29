# KV-cache incremental decoding

During generation, earlier tokens' keys and values never change, so they can be stored and
reused. Each new token then costs one row of attention instead of a full recompute.

**Maths.** At step `t`, `q_t` attends over `[K_cache; k_t]` and `[V_cache; v_t]`. Per-token
cost drops from `O(t * D^2 + t^2 * D)` (recompute) to `O(D^2 + t * D)`. The result is
identical because causal attention never lets a past position see the future.

**Shapes.** Cache per layer: keys and values `(H, T, D_h)`, growing along `T`. `step(tokens)`
takes the next `T_new` ids and returns logits `(T_new, V)`.

**Pitfalls.**
- New tokens need their *absolute* positions (offset by the cache length) for RoPE.
- The causal mask for `T_new > 1` tokens over `T_cache + T_new` keys is offset, not square.
- Cache keys *after* rotation; re-rotating cached keys at each step double-counts position.

Tests: token-by-token and chunked decoding equal the full recompute, greedy generation is
the same with and without the cache, and the model is causal.
