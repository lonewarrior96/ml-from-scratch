import numpy as np
from kv_cache import Decoder, KVCache


def model():
    return Decoder(vocab=11, dim=16, heads=4, layers=2, seed=1)


def test_token_by_token_equals_full_recompute():
    m = model()
    tokens = np.random.randint(0, 11, size=9)
    full = m.forward(tokens)
    cache = KVCache()
    inc = np.concatenate([m.step(tokens[i : i + 1], cache) for i in range(len(tokens))])
    np.testing.assert_allclose(inc, full, atol=1e-10)
    assert cache.length == 9
    assert cache.keys[0].shape == (4, 9, 4)


def test_prefill_then_chunks_equals_full():
    m = model()
    tokens = np.random.randint(0, 11, size=10)
    cache = KVCache()
    parts = [m.step(tokens[:4], cache), m.step(tokens[4:7], cache), m.step(tokens[7:], cache)]
    np.testing.assert_allclose(np.concatenate(parts), m.forward(tokens), atol=1e-10)


def test_greedy_generation_same_with_and_without_cache():
    m = model()
    prompt = np.array([3, 1, 4])
    assert m.generate(prompt, 8, use_cache=True) == m.generate(prompt, 8, use_cache=False)


def test_past_logits_do_not_depend_on_future_tokens():
    m = model()
    a = m.forward(np.array([1, 2, 3, 4, 5]))
    b = m.forward(np.array([1, 2, 3, 9, 9]))
    np.testing.assert_allclose(a[:3], b[:3], atol=1e-12)
    assert not np.allclose(a[3:], b[3:])
