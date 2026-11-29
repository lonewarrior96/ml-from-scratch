import numpy as np
import pytest
from rope import apply_rope, rope_angles


def complex_reference(x, positions, base=10000.0):
    """Treat feature pairs (2i, 2i+1) as complex numbers and multiply by e^{i m theta}."""
    z = x[..., 0::2] + 1j * x[..., 1::2]
    z = z * np.exp(1j * rope_angles(positions, x.shape[-1], base))
    out = np.empty_like(x)
    out[..., 0::2], out[..., 1::2] = z.real, z.imag
    return out


def test_interleaved_matches_complex_multiplication():
    x = np.random.randn(2, 7, 8)
    pos = np.arange(7)
    np.testing.assert_allclose(apply_rope(x, pos, interleaved=True), complex_reference(x, pos))


def test_half_split_equals_interleaved_after_permutation():
    d = 8
    x = np.random.randn(5, d)
    pos = np.arange(3, 8)
    perm = np.stack([np.arange(d // 2), np.arange(d // 2) + d // 2], axis=1).reshape(-1)
    # perm maps interleaved slot -> half-split slot: [0, 4, 1, 5, 2, 6, 3, 7]
    np.testing.assert_allclose(
        apply_rope(x, pos)[:, perm], apply_rope(x[:, perm], pos, interleaved=True)
    )


def test_hand_worked_two_dims():
    # D = 2 gives theta_0 = 1, so position 1 rotates (1, 0) by one radian.
    out = apply_rope(np.array([[1.0, 0.0]]), np.array([1]))
    np.testing.assert_allclose(out, [[np.cos(1.0), np.sin(1.0)]])


@pytest.mark.parametrize("interleaved", [False, True])
def test_position_zero_is_identity_and_norm_is_kept(interleaved):
    x = np.random.randn(6, 16)
    np.testing.assert_allclose(apply_rope(x[:1], np.array([0]), interleaved=interleaved), x[:1])
    out = apply_rope(x, np.arange(6) * 37, interleaved=interleaved)
    np.testing.assert_allclose(np.linalg.norm(out, axis=-1), np.linalg.norm(x, axis=-1))


@pytest.mark.parametrize("interleaved", [False, True])
def test_dot_product_depends_only_on_relative_position(interleaved):
    q, k = np.random.randn(1, 16), np.random.randn(1, 16)

    def score(m, n):
        qm = apply_rope(q, np.array([m]), interleaved=interleaved)
        kn = apply_rope(k, np.array([n]), interleaved=interleaved)
        return float((qm @ kn.T).item())

    assert score(5, 2) == pytest.approx(score(105, 102))
    assert score(5, 2) == pytest.approx(score(3, 0))
    assert score(5, 2) != pytest.approx(score(5, 3))


def test_odd_dimension_rejected():
    with pytest.raises(ValueError):
        apply_rope(np.zeros((2, 5)), np.arange(2))
