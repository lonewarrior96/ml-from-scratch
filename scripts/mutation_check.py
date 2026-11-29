"""Break one line in each implementation and check that its tests go red.

Usage: python scripts/mutation_check.py
Each mutation is applied to a working copy of the file, the folder's tests are run, and the
file is restored. Exit status is non-zero if any mutation survives (tests still pass).
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# (file, original text, mutated text, what the bug is)
MUTATIONS = [
    (
        "01_softmax/softmax.py",
        "return y * (dy - np.sum(dy * y, axis=axis, keepdims=True))",
        "return y * dy",
        "softmax backward drops the sum term",
    ),
    (
        "02_cross_entropy/cross_entropy.py",
        "targets] += 1.0 - smoothing",
        "targets] += 1.0",
        "smoothing not removed from true class",
    ),
    (
        "03_layernorm_rmsnorm/norms.py",
        "var = x.var(axis=-1, keepdims=True)",
        "var = x.var(axis=-1, keepdims=True, ddof=1)",
        "unbiased variance in LayerNorm",
    ),
    (
        "04_attention/attention.py",
        "scale = 1.0 / np.sqrt(d) if",
        "scale = 1.0 / d if",
        "scale by 1/d instead of 1/sqrt(d)",
    ),
    (
        "05_multi_head_attention/mha.py",
        "/ math.sqrt(self.head_dim)",
        "/ math.sqrt(self.embed_dim)",
        "scale by full width",
    ),
    (
        "06_rope/rope.py",
        "np.concatenate([x1 * cos - x2 * sin,",
        "np.concatenate([x1 * cos + x2 * sin,",
        "wrong rotation sign (half-split)",
    ),
    ("07_kv_cache/kv_cache.py", "k=tk - tq)", "k=0)", "causal mask not offset by cache length"),
    (
        "08_transformer_block/block.py",
        "x = x + self.attn(self.ln1(x))",
        "x = self.attn(self.ln1(x))",
        "missing residual",
    ),
    (
        "09_adam/adam.py",
        "bc1 = 1.0 - self.beta1**self.t",
        "bc1 = 1.0",
        "no first-moment bias correction",
    ),
    (
        "10_lr_schedules/schedules.py",
        "progress = (step - warmup_steps) / (total_steps - warmup_steps)",
        "progress = step / total_steps",
        "cosine progress ignores warmup",
    ),
    (
        "11_bpe_tokenizer/bpe.py",
        "(kv[1], (-kv[0][0], -kv[0][1]))",
        "(kv[1], (kv[0][0], kv[0][1]))",
        "tie-break reversed",
    ),
    (
        "12_decoding/decoding.py",
        "n_keep = int(np.searchsorted(cum, p) + 1)",
        "n_keep = int(np.searchsorted(cum, p))",
        "top-p drops the token that crosses p",
    ),
    (
        "13_lora/lora.py",
        "return y + self.scaling * (x @ self.lora_a.T)",
        "return y + (x @ self.lora_a.T)",
        "unmerged path forgets alpha / r",
    ),
    (
        "14_dropout/dropout.py",
        "mask = (rng.random(x.shape) >= p) / (1.0 - p)",
        "mask = (rng.random(x.shape) >= p) * 1.0",
        "no inverted-dropout scaling",
    ),
    (
        "15_conv2d_im2col/conv2d.py",
        "stride * wo : stride] += cols[:, :, i, j]",
        "stride * wo : stride] = cols[:, :, i, j]",
        "col2im overwrites instead of adding",
    ),
    (
        "16_batchnorm/batchnorm.py",
        "unbiased = var * m / (m - 1)",
        "unbiased = var",
        "biased variance in running stats",
    ),
    (
        "17_logistic_regression/logreg.py",
        "reg[-1, -1] = 0.0",
        "reg[-1, -1] = 1.0",
        "intercept penalised",
    ),
    (
        "18_kmeans/kmeans.py",
        "rng.choice(n, p=closest / total)",
        "rng.integers(n)",
        "uniform seeding, not D^2",
    ),
    ("19_pca/pca.py", "var = S**2 / (n - 1)", "var = S**2 / n", "population variance"),
    (
        "20_autograd/autograd.py",
        "self.grad += other.data * out.grad",
        "self.grad = other.data * out.grad",
        "gradient overwritten, not accumulated",
    ),
    (
        "21_char_gpt/tinygpt.py",
        "torch.ones(t, t, dtype=torch.bool), 1)",
        "torch.ones(t, t, dtype=torch.bool), 2)",
        "causal mask leaks the next token",
    ),
]


def main() -> int:
    survived = 0
    for rel, old, new, what in MUTATIONS:
        path = ROOT / rel
        source = path.read_text(encoding="utf-8")
        if source.count(old) != 1:
            print(f"SKIP  {rel}: pattern found {source.count(old)} times")
            survived += 1
            continue
        try:
            path.write_text(source.replace(old, new), encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-q",
                    "-x",
                    "-p",
                    "no:cacheprovider",
                    str(path.parent),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
        finally:
            path.write_text(source, encoding="utf-8")
        killed = proc.returncode != 0
        survived += not killed
        print(f"{'KILLED' if killed else 'SURVIVED':8s} {rel:40s} {what}")
    print(f"\n{len(MUTATIONS) - survived}/{len(MUTATIONS)} mutations caught")
    return 1 if survived else 0


if __name__ == "__main__":
    raise SystemExit(main())
