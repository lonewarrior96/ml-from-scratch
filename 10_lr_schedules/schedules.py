"""Learning-rate schedules as pure functions of the step number."""

import math


def warmup_cosine(
    step: int, base_lr: float, warmup_steps: int, total_steps: int, min_lr: float = 0.0
) -> float:
    """Linear warmup from 0 to ``base_lr`` over ``warmup_steps``, then cosine decay to
    ``min_lr`` at ``total_steps``; held at ``min_lr`` afterwards."""
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def warmup_linear(step: int, base_lr: float, warmup_steps: int, total_steps: int) -> float:
    """Linear warmup, then linear decay to 0 at ``total_steps``."""
    if step < warmup_steps:
        return base_lr * step / warmup_steps
    return base_lr * max(0.0, (total_steps - step) / (total_steps - warmup_steps))


def inverse_sqrt(step: int, base_lr: float, warmup_steps: int) -> float:
    """The original transformer schedule, scaled so the peak equals ``base_lr``:
    linear warmup, then decay proportional to 1 / sqrt(step)."""
    step = max(step, 1)
    return base_lr * min(step / warmup_steps, math.sqrt(warmup_steps / step))
