# ml-from-scratch

Machine-learning and deep-learning building blocks written from scratch in NumPy and PyTorch,
each one tested against a trusted reference.

![Demo: pytest runs the attention, multi-head attention and Adam tests; all 17 pass against PyTorch references](docs/demo.gif)

[![CI](https://github.com/lonewarrior96/ml-from-scratch/actions/workflows/ci.yml/badge.svg)](https://github.com/lonewarrior96/ml-from-scratch/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776ab)

## Quick start

```bash
git clone https://github.com/lonewarrior96/ml-from-scratch.git
cd ml-from-scratch
uv sync                                    # NumPy, PyTorch (CPU), scikit-learn, pytest, ruff
uv run pytest                              # 127 tests, a few seconds on a laptop CPU
uv run pytest 04_attention                 # one topic
uv run python scripts/mutation_check.py    # every topic's tests catch a planted bug
```

Every folder holds one idea: a short, typed implementation, a README with the maths, shapes
and common pitfalls, and pytest tests. The tests compare against `torch.nn` /
`torch.nn.functional`, scikit-learn or a hand-worked example, and check gradients with finite
differences where there is a backward pass.

## Contents

| # | Topic | Library | Checked against |
| -: | --- | --- | --- |
| 01 | [Softmax and log-softmax, stable](01_softmax) | NumPy | `torch.softmax`, finite differences |
| 02 | [Cross-entropy with label smoothing](02_cross_entropy) | NumPy | `F.cross_entropy` |
| 03 | [LayerNorm and RMSNorm, forward and backward](03_layernorm_rmsnorm) | NumPy | `F.layer_norm`, `F.rms_norm` |
| 04 | [Scaled dot-product attention with masks](04_attention) | NumPy | `F.scaled_dot_product_attention` |
| 05 | [Multi-head attention](05_multi_head_attention) | PyTorch | `nn.MultiheadAttention` |
| 06 | [Rotary position embedding (RoPE)](06_rope) | NumPy | complex multiplication, relative-position property |
| 07 | [KV-cache incremental decoding](07_kv_cache) | NumPy | full recompute |
| 08 | [Causal transformer block](08_transformer_block) | PyTorch | `nn.TransformerEncoderLayer`, `gradcheck` |
| 09 | [Adam and AdamW](09_adam) | NumPy | `torch.optim.Adam`, `torch.optim.AdamW` |
| 10 | [Learning-rate schedules: warmup + cosine](10_lr_schedules) | Python | `CosineAnnealingLR`, hand-worked values |
| 11 | [BPE tokenizer: train, encode, decode](11_bpe_tokenizer) | Python | hand-worked merges, round trips |
| 12 | [Beam search and top-k / top-p sampling](12_decoding) | NumPy | brute-force search, hand-worked filters |
| 13 | [LoRA linear layer with merge](13_lora) | PyTorch | merged equals unmerged, `gradcheck` |
| 14 | [Dropout, train and eval](14_dropout) | NumPy | `nn.Dropout` statistics |
| 15 | [Conv2d via im2col](15_conv2d_im2col) | NumPy | `F.conv2d` forward and gradients |
| 16 | [Batch norm, train and eval](16_batchnorm) | NumPy | `nn.BatchNorm1d`, `nn.BatchNorm2d` |
| 17 | [Logistic regression with L2](17_logistic_regression) | NumPy | `sklearn.linear_model.LogisticRegression` |
| 18 | [k-means with k-means++](18_kmeans) | NumPy | `sklearn.cluster.KMeans` |
| 19 | [PCA via SVD](19_pca) | NumPy | `sklearn.decomposition.PCA` |
| 20 | [A tiny scalar autograd engine](20_autograd) | Python | PyTorch autograd on a small MLP |
| 21 | [Tiny character-level GPT](21_char_gpt) | PyTorch | trains in under a minute on CPU |

## Running the tests

Python 3.10 or newer (CI uses 3.12). With [uv](https://docs.astral.sh/uv/):

```bash
uv sync            # installs NumPy, PyTorch (CPU wheels on Linux), scikit-learn, pytest, ruff
uv run pytest      # 127 tests, a few seconds on a laptop CPU
uv run ruff check .
```

Or with pip:

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy torch scikit-learn pytest ruff
pytest
```

Run one topic with `pytest 06_rope`. Each folder is self-contained; pytest puts the folder
on the import path, so tests import their module directly (`from rope import apply_rope`).

## Are the tests any good?

A test suite that still passes when the code is wrong proves nothing. `scripts/mutation_check.py`
breaks one line in every implementation (a sign, an index, a missing term) and checks that the
folder's tests then fail. Run it with `uv run python scripts/mutation_check.py`.

## Conventions

- Deterministic: tests seed `random`, NumPy and PyTorch; comparisons run in float64.
- CPU only, no downloads at test time; the one dataset (Shakespeare's sonnets, public domain)
  is checked in at 100 kB.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## Licence

[MIT](LICENSE), copyright Vaibhav D A.
