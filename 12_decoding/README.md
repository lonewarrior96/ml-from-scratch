# Beam search and top-k / top-p sampling

Ways to turn a model's next-token distribution into text: search for a high-probability
sequence (greedy, beam), or sample from a trimmed distribution (top-k, nucleus).

**Maths.** Beam search keeps the `k` best partial sequences by total `sum log p`; a finished
hypothesis is ranked by `log p / length^alpha` (`alpha = 0`: raw log-probability). Top-k
keeps the `k` largest logits. Top-p keeps the smallest prefix of the sorted distribution
whose mass reaches `p`. Temperature divides logits by `T` before either filter.

**Shapes.** A step function maps a token list to log-probabilities `(V,)`. Filters map
logits `(V,)` to logits `(V,)` with dropped entries at `-inf`.

**Pitfalls.**
- Beam search with `alpha = 0` prefers short outputs; length normalisation counters that.
- Top-p must always keep the most likely token, even when it alone exceeds `p`.
- Apply temperature *before* top-p: it changes which tokens make the nucleus.

Tests: a wide beam equals brute-force search, a beam of 1 equals greedy, a trap where beam
beats greedy, hand-worked filters, and sampling frequencies.
