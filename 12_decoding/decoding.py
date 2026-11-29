"""Decoding strategies: greedy, beam search, and top-k / top-p (nucleus) sampling."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]
# Given the tokens so far, return next-token log-probabilities of shape (V,).
StepFn = Callable[[list[int]], Array]


def greedy(step: StepFn, prefix: list[int], eos: int, max_new: int) -> list[int]:
    out = list(prefix)
    for _ in range(max_new):
        nxt = int(np.argmax(step(out)))
        out.append(nxt)
        if nxt == eos:
            break
    return out


@dataclass
class Hypothesis:
    tokens: list[int]
    logp: float

    def score(self, n_prefix: int, length_penalty: float) -> float:
        length = max(len(self.tokens) - n_prefix, 1)
        return self.logp / length**length_penalty


def beam_search(
    step: StepFn,
    prefix: list[int],
    eos: int,
    max_new: int,
    beam_size: int,
    length_penalty: float = 0.0,
) -> Hypothesis:
    """Keep the ``beam_size`` best partial sequences each step. A candidate that emits
    ``eos`` is finished; the rest continue. Returns the best finished hypothesis, ranked
    by ``logp / length ** length_penalty``."""
    n = len(prefix)
    live = [Hypothesis(list(prefix), 0.0)]
    finished: list[Hypothesis] = []
    for _ in range(max_new):
        candidates = [
            Hypothesis(h.tokens + [tok], h.logp + float(lp))
            for h in live
            for tok, lp in enumerate(step(h.tokens))
        ]
        candidates.sort(key=lambda h: h.logp, reverse=True)
        live = []
        for h in candidates[:beam_size]:
            (finished if h.tokens[-1] == eos else live).append(h)
        if not live:
            break
    finished.extend(live)  # sequences that hit max_new without emitting eos
    return max(finished, key=lambda h: h.score(n, length_penalty))


def top_k_filter(logits: Array, k: int) -> Array:
    """Keep the k largest logits (ties at the cut-off are kept), set the rest to -inf."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits.copy()
    kth = np.sort(logits)[-k]
    return np.where(logits >= kth, logits, -np.inf)


def top_p_filter(logits: Array, p: float) -> Array:
    """Keep the smallest set of most likely tokens whose total probability reaches ``p``."""
    order = np.argsort(-logits, kind="stable")
    probs = np.exp(logits[order] - logits[order[0]])
    probs /= probs.sum()
    cum = np.cumsum(probs)
    n_keep = int(np.searchsorted(cum, p) + 1)  # first index where cum >= p, inclusive
    out = np.full_like(logits, -np.inf)
    keep = order[: min(n_keep, len(order))]
    out[keep] = logits[keep]
    return out


def sample(
    logits: Array,
    rng: np.random.Generator,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
) -> int:
    """Temperature first, then top-k, then top-p, then draw from the renormalised softmax."""
    if temperature == 0.0:
        return int(np.argmax(logits))
    z = logits / temperature
    z = top_k_filter(z, top_k)
    if top_p < 1.0:
        z = top_p_filter(z, top_p)
    probs = np.exp(z - z.max())
    probs /= probs.sum()
    return int(rng.choice(len(probs), p=probs))
