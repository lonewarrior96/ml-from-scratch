import numpy as np
import pytest
import torch
import torch.nn.functional as F
from cross_entropy import cross_entropy


def torch_reference(logits, targets, smoothing, ignore_index=-100):
    t = torch.tensor(logits, requires_grad=True)
    loss = F.cross_entropy(
        t, torch.tensor(targets), label_smoothing=smoothing, ignore_index=ignore_index
    )
    loss.backward()
    return loss.item(), t.grad.numpy()


@pytest.mark.parametrize("smoothing", [0.0, 0.1, 0.3])
def test_loss_and_grad_match_torch(smoothing):
    logits = np.random.randn(8, 5) * 3
    targets = np.random.randint(0, 5, size=8)
    loss, grad = cross_entropy(logits, targets, smoothing)
    ref_loss, ref_grad = torch_reference(logits, targets, smoothing)
    assert loss == pytest.approx(ref_loss, abs=1e-10)
    np.testing.assert_allclose(grad, ref_grad, atol=1e-12)


def test_ignore_index_matches_torch():
    logits = np.random.randn(6, 4)
    targets = np.array([0, -100, 3, 2, -100, 1])
    loss, grad = cross_entropy(logits, targets, 0.2)
    ref_loss, ref_grad = torch_reference(logits, targets, 0.2)
    assert loss == pytest.approx(ref_loss, abs=1e-10)
    np.testing.assert_allclose(grad, ref_grad, atol=1e-12)
    assert np.all(grad[[1, 4]] == 0)


def test_hand_worked_uniform_logits():
    # Uniform logits over C classes give loss log(C) whatever the smoothing.
    loss, _ = cross_entropy(np.zeros((3, 4)), np.array([0, 1, 2]), 0.25)
    assert loss == pytest.approx(np.log(4))


def test_gradient_finite_difference():
    logits = np.random.randn(4, 6)
    targets = np.array([1, 0, 5, 3])
    _, grad = cross_entropy(logits, targets, 0.1)
    eps = 1e-6
    num = np.zeros_like(logits)
    for idx in np.ndindex(*logits.shape):
        lp, lm = logits.copy(), logits.copy()
        lp[idx] += eps
        lm[idx] -= eps
        num[idx] = (cross_entropy(lp, targets, 0.1)[0] - cross_entropy(lm, targets, 0.1)[0]) / (
            2 * eps
        )
    np.testing.assert_allclose(grad, num, atol=1e-7)


def test_stable_for_large_logits():
    logits = np.array([[1e4, 0.0, -1e4]])
    loss, grad = cross_entropy(logits, np.array([0]))
    assert np.isfinite(loss) and loss == pytest.approx(0.0, abs=1e-12)
    assert np.all(np.isfinite(grad))
