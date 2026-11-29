"""A tiny NumPy decoder with a key/value cache for incremental decoding.

Each layer is ``x + attn(x)`` then ``x + mlp(x)`` with causal multi-head attention and
rotary positions. ``forward`` recomputes everything; ``Decoder.step`` with a ``KVCache``
processes only the new tokens and reuses the stored keys and values.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def _rope(x: Array, positions: Array) -> Array:
    d = x.shape[-1]
    ang = positions[:, None] * (10000.0 ** (-np.arange(0, d, 2) / d))[None, :]
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return np.concatenate(
        [x1 * np.cos(ang) - x2 * np.sin(ang), x1 * np.sin(ang) + x2 * np.cos(ang)], axis=-1
    )


@dataclass
class LayerWeights:
    wq: Array
    wk: Array
    wv: Array
    wo: Array
    w1: Array
    w2: Array


@dataclass
class KVCache:
    """Per-layer keys and values, each (H, T, Dh), growing along T."""

    keys: list[Array] = field(default_factory=list)
    values: list[Array] = field(default_factory=list)

    @property
    def length(self) -> int:
        return 0 if not self.keys else self.keys[0].shape[1]


class Decoder:
    def __init__(self, vocab: int, dim: int, heads: int, layers: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.heads, self.dh = heads, dim // heads
        s = 1.0 / np.sqrt(dim)
        self.embed = rng.normal(0, 1, (vocab, dim))
        self.unembed = rng.normal(0, s, (dim, vocab))
        self.layers = [
            LayerWeights(
                *(rng.normal(0, s, (dim, dim)) for _ in range(4)),
                rng.normal(0, s, (dim, 4 * dim)),
                rng.normal(0, s, (4 * dim, dim)),
            )
            for _ in range(layers)
        ]

    def _heads(self, x: Array) -> Array:  # (T, D) -> (H, T, Dh)
        return x.reshape(x.shape[0], self.heads, self.dh).transpose(1, 0, 2)

    def _attend(self, q: Array, k: Array, v: Array) -> Array:
        tq, tk = q.shape[1], k.shape[1]
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(self.dh)
        allowed = np.tril(np.ones((tq, tk), dtype=bool), k=tk - tq)  # offset by cache length
        scores = np.where(allowed, scores, -np.inf)
        w = np.exp(scores - scores.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        return (w @ v).transpose(1, 0, 2).reshape(tq, -1)

    def step(self, tokens: NDArray[np.int64], cache: KVCache) -> Array:
        """Run only ``tokens`` (the next T ids) and extend ``cache``. Returns logits (T, V)."""
        start = cache.length
        positions = np.arange(start, start + len(tokens), dtype=np.float64)
        x = self.embed[tokens]
        for i, w in enumerate(self.layers):
            q = _rope(self._heads(x @ w.wq), positions)
            k = _rope(self._heads(x @ w.wk), positions)
            v = self._heads(x @ w.wv)
            if i < len(cache.keys):
                k = np.concatenate([cache.keys[i], k], axis=1)
                v = np.concatenate([cache.values[i], v], axis=1)
                cache.keys[i], cache.values[i] = k, v
            else:
                cache.keys.append(k)
                cache.values.append(v)
            x = x + self._attend(q, k, v) @ w.wo
            x = x + np.maximum(x @ w.w1, 0.0) @ w.w2
        return x @ self.unembed

    def forward(self, tokens: NDArray[np.int64]) -> Array:
        """Full recompute with no cache. Returns logits (T, V)."""
        return self.step(tokens, KVCache())

    def generate(self, prompt: NDArray[np.int64], n_new: int, use_cache: bool = True) -> list[int]:
        """Greedy decoding, with or without the cache."""
        out = list(prompt)
        cache = KVCache()
        logits = self.step(np.asarray(prompt), cache) if use_cache else None
        for _ in range(n_new):
            if not use_cache:
                logits = self.forward(np.asarray(out))
            nxt = int(np.argmax(logits[-1]))
            out.append(nxt)
            if use_cache:
                logits = self.step(np.array([nxt]), cache)
        return out
