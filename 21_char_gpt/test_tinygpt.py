import math

import torch
from tinygpt import Config, TinyGPT, load_text, train


def small_config(steps=60):
    return Config(
        block=32,
        dim=32,
        heads=2,
        layers=1,
        batch=16,
        steps=steps,
        lr=3e-3,
        warmup=10,
        eval_every=30,
        seed=0,
    )


def test_data_is_the_sonnets():
    text, stoi, chars = load_text()
    assert text.lstrip().startswith("THE SONNETS")
    assert "Gutenberg" not in text
    assert len(chars) == len(stoi) < 100


def test_loss_starts_near_uniform_and_drops():
    _, stoi, _ = load_text()
    _, curve = train(small_config(), verbose=False)
    first_val, last_val = curve[0][2], curve[-1][2]
    assert abs(first_val - math.log(len(stoi))) < 1.0
    assert last_val < first_val - 0.8


def test_training_is_deterministic():
    _, a = train(small_config(steps=20), verbose=False)
    _, b = train(small_config(steps=20), verbose=False)
    assert a == b


def test_model_is_causal_and_generates():
    torch.manual_seed(0)
    model = TinyGPT(40, small_config()).eval()
    x = torch.randint(0, 40, (1, 10))
    y = x.clone()
    y[0, 6:] = (y[0, 6:] + 1) % 40
    torch.testing.assert_close(model(x)[0, :6], model(y)[0, :6])
    assert model.generate(x, 5).shape == (1, 15)
