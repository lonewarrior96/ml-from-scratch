# Rotary position embedding (RoPE)

Encodes position by rotating pairs of query/key features by an angle proportional to the
token's position, so attention scores depend on *relative* distance.

**Maths.** For pair `i` at position `m`, angle `m * theta_i` with `theta_i = base^(-2i/D)`:
`(x1, x2) -> (x1 cos - x2 sin, x1 sin + x2 cos)`. Because rotations compose,
`<R_m q, R_n k> = <q, R_{n-m} k>`: the score depends only on `n - m`.

**Shapes.** `x (..., L, D)` with even `D`, `positions (L,)`. Output has the input's shape.
Apply it to queries and keys, never to values.

**Pitfalls.**
- Two layouts exist: pairs `(i, i + D/2)` (GPT-NeoX, Hugging Face) and pairs `(2i, 2i+1)`
  (original paper, Meta). Weights trained with one give garbage with the other.
- With a KV cache, rotate new tokens by their absolute positions, not `0..L-1`.
- Compute angles in float64/float32; at long context, low precision drifts.

Tests: interleaved layout equals complex multiplication, the two layouts agree up to a
permutation, a hand-worked rotation, norm preservation, and the relative-position property.
