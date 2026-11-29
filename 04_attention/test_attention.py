import numpy as np
import torch
import torch.nn.functional as F
from attention import causal_mask, padding_mask, scaled_dot_product_attention


def qkv(b=2, h=3, lq=5, lk=5, d=4):
    return np.random.randn(b, h, lq, d), np.random.randn(b, h, lk, d), np.random.randn(b, h, lk, d)


def torch_sdpa(q, k, v, **kw):
    t = [torch.from_numpy(a) for a in (q, k, v)]
    if "attn_mask" in kw:
        kw["attn_mask"] = torch.from_numpy(kw["attn_mask"])
    return F.scaled_dot_product_attention(*t, **kw).numpy()


def test_no_mask_matches_torch():
    q, k, v = qkv(lk=7)
    out, w = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(out, torch_sdpa(q, k, v), atol=1e-12)
    np.testing.assert_allclose(w.sum(-1), 1.0, atol=1e-12)


def test_causal_matches_torch():
    q, k, v = qkv()
    out, w = scaled_dot_product_attention(q, k, v, causal=True)
    np.testing.assert_allclose(out, torch_sdpa(q, k, v, is_causal=True), atol=1e-12)
    assert np.all(np.triu(w[0, 0], k=1) == 0)


def test_padding_mask_matches_torch():
    q, k, v = qkv(lk=6)
    mask = padding_mask(np.array([6, 3]), 6)
    out, w = scaled_dot_product_attention(q, k, v, mask=mask)
    np.testing.assert_allclose(out, torch_sdpa(q, k, v, attn_mask=mask), atol=1e-12)
    assert np.all(w[1, :, :, 3:] == 0)


def test_causal_with_cached_keys():
    # Two new queries over six keys: query 0 sees keys 0..4, query 1 sees all six.
    m = causal_mask(2, 6)
    assert m.tolist() == [[True] * 5 + [False], [True] * 6]


def test_hand_worked_one_query():
    # Equal scores average the values; a dominant score picks one value.
    q = np.array([[0.0, 0.0]])
    k = np.array([[1.0, 0.0], [0.0, 1.0]])
    v = np.array([[2.0], [4.0]])
    out, _ = scaled_dot_product_attention(q, k, v)
    np.testing.assert_allclose(out, [[3.0]])
    out, _ = scaled_dot_product_attention(np.array([[100.0, 0.0]]), k, v)
    np.testing.assert_allclose(out, [[2.0]], atol=1e-12)


def test_fully_masked_row_gives_zeros_not_nan():
    q, k, v = qkv(b=1, h=1, lq=2, lk=3)
    mask = np.array([[True, True, False], [False, False, False]])
    out, w = scaled_dot_product_attention(q, k, v, mask=mask)
    assert np.all(np.isfinite(out))
    assert np.all(out[..., 1, :] == 0) and np.all(w[..., 1, :] == 0)
