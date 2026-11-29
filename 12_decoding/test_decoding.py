import itertools

import numpy as np
import pytest
from decoding import beam_search, greedy, sample, top_k_filter, top_p_filter

V, EOS = 4, 0


def markov_step(seed=0):
    """Next-token log-probs depend on the last token only."""
    table = np.log(np.random.default_rng(seed).dirichlet(np.ones(V) * 0.7, size=V))
    return lambda tokens: table[tokens[-1]]


def brute_force(step, prefix, max_new):
    best, best_lp = None, -np.inf
    for n in range(1, max_new + 1):
        for seq in itertools.product(range(V), repeat=n):
            if EOS in seq[:-1] or (n < max_new and seq[-1] != EOS):
                continue
            toks, lp = list(prefix), 0.0
            for t in seq:
                lp += step(toks)[t]
                toks.append(t)
            if lp > best_lp:
                best, best_lp = toks, lp
    return best, best_lp


@pytest.mark.parametrize("seed", range(5))
def test_wide_beam_is_exact(seed):
    step = markov_step(seed)
    hyp = beam_search(step, [1], EOS, max_new=4, beam_size=V**4)
    toks, lp = brute_force(step, [1], 4)
    assert hyp.tokens == toks and hyp.logp == pytest.approx(lp)


@pytest.mark.parametrize("seed", range(5))
def test_beam_of_one_is_greedy(seed):
    step = markov_step(seed)
    assert beam_search(step, [2], EOS, 6, beam_size=1).tokens == greedy(step, [2], EOS, 6)


def test_beam_beats_greedy_on_a_trap():
    # Greedy takes token 1 (p=0.6) but every continuation after it is poor.
    def step(tokens):
        if len(tokens) == 1:
            return np.log([1e-9, 0.6, 0.4 - 1e-9, 1e-9])
        if tokens[-1] == 1:
            return np.log([0.25, 0.25, 0.25, 0.25])
        return np.log([1.0 - 3e-9, 1e-9, 1e-9, 1e-9])

    assert greedy(step, [3], EOS, 2) == [3, 1, 0]
    assert beam_search(step, [3], EOS, 2, beam_size=2).tokens == [3, 2, 0]


def test_top_k_and_top_p_hand_worked():
    logits = np.log([0.5, 0.15, 0.3, 0.05])
    assert np.isfinite(top_k_filter(logits, 2)).tolist() == [True, False, True, False]
    assert np.isfinite(top_p_filter(logits, 0.75)).tolist() == [True, False, True, False]
    assert np.isfinite(top_p_filter(logits, 0.9)).tolist() == [True, True, True, False]
    assert np.isfinite(top_p_filter(logits, 0.1)).tolist() == [True, False, False, False]


def test_sampling_frequencies_follow_the_filtered_distribution():
    rng = np.random.default_rng(0)
    logits = np.log([0.5, 0.15, 0.3, 0.05])
    draws = np.array([sample(logits, rng, top_k=2) for _ in range(20000)])
    freq = np.bincount(draws, minlength=4) / len(draws)
    np.testing.assert_allclose(freq, [0.625, 0.0, 0.375, 0.0], atol=0.015)


def test_temperature_zero_is_argmax_and_low_temperature_sharpens():
    rng = np.random.default_rng(0)
    logits = np.log([0.4, 0.35, 0.25])
    assert sample(logits, rng, temperature=0.0) == 0
    draws = [sample(logits, rng, temperature=0.05) for _ in range(500)]
    assert np.mean(np.array(draws) == 0) > 0.9
