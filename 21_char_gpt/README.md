# Tiny character-level GPT

A 3-layer, 0.35M-parameter GPT trained on Shakespeare's sonnets, one character at a time. It
trains in under a minute on a laptop CPU with a fixed seed.

**Maths.** Next-character prediction: minimise `-(1/T) sum_t log p(x_{t+1} | x_1..x_t)`.
Token plus learned position embeddings, pre-norm causal blocks, a final LayerNorm, and an
output layer tied to the input embedding. AdamW, linear warmup then cosine decay, gradient
clipping at 1.0.

**Shapes.** Input ids `(B, T)` with `T = 64`; logits `(B, T, V)` with `V` = number of distinct
characters (64).

**Pitfalls.**
- With tied weights, default `N(0, 1)` embedding init makes the first loss about 20 instead of
  `log V = 4.16`; initialise with `std = 0.02`.
- Validation loss bottoms out near step 1,100 while training loss keeps falling: 100 kB of
  text is small, so the model starts to memorise.

Run `python 21_char_gpt/tinygpt.py` (about 45 s on an Apple-silicon CPU, 4 threads).

![loss curve](loss.svg)

| step | train | validation |
| ---: | ----: | ---------: |
| 0 | 4.17 | 4.17 |
| 500 | 1.76 | 1.90 |
| 1000 | 1.48 | 1.76 |
| 1500 | 1.32 | 1.75 |

Sample after training (prompt "Shall I", temperature 0.8):

```text
Shall I be thrang
No long the impleg.   bounters are that bears,
    But my all then ightly descek needs mine
    Let time's with with thought all thy seasur'd more hears age;
```

**Data.** `data/sonnets.txt` is *Shakespeare's Sonnets* (1609) from Project Gutenberg
eBook #1041, with the Gutenberg header and footer lines removed. The text is in the
public domain.

Tests: the data file, initial loss near `log V`, loss drops, training is deterministic, the
model is causal, and generation works.
