# Contributing

Fixes, clearer explanations and new topics are welcome.

## Setup

```bash
uv sync
uv run pytest
```

## Before you open a pull request

- `uv run ruff check . && uv run ruff format --check .` passes.
- `uv run pytest` passes.
- `uv run python scripts/mutation_check.py` passes. If you add a topic, add a planted bug
  for it there so the check proves its tests can fail.

## Adding a topic

Use the next free number, `NN_topic_name/`, with three files:

- `topic.py`: a short, typed implementation. NumPy or plain Python where possible.
- `test_topic.py`: checks against a trusted reference (`torch`, scikit-learn, or a
  hand-worked example), plus a finite-difference gradient check if there is a backward pass.
  Seed every random source and compare in float64.
- `README.md`: the maths, the shapes and the common pitfalls.

Then add a row to the table in the root README. Tests must run on CPU with no downloads.
