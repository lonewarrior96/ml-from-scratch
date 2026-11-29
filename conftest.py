"""Shared pytest setup: fixed seeds and single-threaded torch for repeatable CPU runs."""

import random

import numpy as np
import pytest
import torch


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


torch.set_num_threads(1)
