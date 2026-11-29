# LoRA linear layer

Low-rank adaptation: fine-tune a large frozen weight matrix by learning only a small
low-rank correction, then fold it back in for free inference.

**Maths.** `y = x W^T + b + (alpha / r) x A^T B^T` with `A (r, in)`, `B (out, r)`, `r << in`.
`B = 0` at the start, so training begins from the pretrained model. Merging sets
`W <- W + (alpha / r) B A`; unmerging subtracts it again.

**Shapes.** Input `(..., in)`, output `(..., out)`. Trainable parameters: `r * (in + out)`
instead of `in * out`.

**Pitfalls.**
- Initialise `B` (not `A`) to zero; if both are zero the gradients of both are zero forever.
- Keep the `alpha / r` scaling identical in the merged and unmerged paths.
- Do not merge twice: track a flag, or the update is added two times.
- Freeze the base bias too, or it quietly trains.

Tests: equals the base layer at init, only `A` and `B` train, merged equals unmerged and
unmerge restores `W`, the update has rank `r`, the explicit formula, and `gradcheck`.
