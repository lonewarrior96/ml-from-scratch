"""A tiny character-level GPT that trains on Shakespeare's sonnets in about a minute on CPU.

Run ``python 21_char_gpt/tinygpt.py`` to train with the defaults, print the loss and a
sample, and write ``loss.svg``.
"""

import math
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

DATA = Path(__file__).parent / "data" / "sonnets.txt"


@dataclass
class Config:
    block: int = 64
    dim: int = 96
    heads: int = 4
    layers: int = 3
    batch: int = 32
    steps: int = 1500
    lr: float = 3e-3
    warmup: int = 100
    eval_every: int = 100
    seed: int = 1337


class Block(nn.Module):
    def __init__(self, dim: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.qkv, self.proj = nn.Linear(dim, 3 * dim), nn.Linear(dim, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x: Tensor) -> Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, self.heads, d // self.heads).transpose(1, 2) for z in (q, k, v))
        att = (q @ k.transpose(-2, -1)) / math.sqrt(d // self.heads)
        att = att.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
        x = x + self.proj((att.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, cfg: Config) -> None:
        super().__init__()
        self.block = cfg.block
        self.tok = nn.Embedding(vocab, cfg.dim)
        self.pos = nn.Embedding(cfg.block, cfg.dim)
        self.blocks = nn.Sequential(*(Block(cfg.dim, cfg.heads) for _ in range(cfg.layers)))
        self.ln = nn.LayerNorm(cfg.dim)
        self.head = nn.Linear(cfg.dim, vocab, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        # Small GPT-2 style init. With tied weights, N(0, 1) embeddings would make the
        # initial logits huge and the first loss far above log(vocab).
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx: Tensor) -> Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        return self.head(self.ln(self.blocks(x)))

    @torch.no_grad()
    def generate(self, idx: Tensor, n: int, temperature: float = 0.8) -> Tensor:
        for _ in range(n):
            logits = self(idx[:, -self.block :])[:, -1] / temperature
            idx = torch.cat([idx, torch.multinomial(logits.softmax(-1), 1)], dim=1)
        return idx


def load_text() -> tuple[str, dict[str, int], list[str]]:
    text = DATA.read_text(encoding="utf-8")
    chars = sorted(set(text))
    return text, {c: i for i, c in enumerate(chars)}, chars


def batches(data: Tensor, cfg: Config, g: torch.Generator) -> tuple[Tensor, Tensor]:
    ix = torch.randint(len(data) - cfg.block - 1, (cfg.batch,), generator=g)
    x = torch.stack([data[i : i + cfg.block] for i in ix])
    y = torch.stack([data[i + 1 : i + cfg.block + 1] for i in ix])
    return x, y


def train(cfg: Config, verbose: bool = True) -> tuple[TinyGPT, list[tuple[int, float, float]]]:
    """Train and return the model plus (step, train loss, validation loss) checkpoints."""
    torch.manual_seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    text, stoi, _ = load_text()
    data = torch.tensor([stoi[c] for c in text])
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    model = TinyGPT(len(stoi), cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=0.1, betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        if step < cfg.warmup:
            return cfg.lr * (step + 1) / cfg.warmup
        progress = (step - cfg.warmup) / max(1, cfg.steps - cfg.warmup)
        return 0.1 * cfg.lr + 0.45 * cfg.lr * (1 + math.cos(math.pi * progress))

    @torch.no_grad()
    def evaluate(split_data: Tensor) -> float:
        model.eval()
        eg = torch.Generator().manual_seed(0)
        losses = []
        for _ in range(10):
            x, y = batches(split_data, cfg, eg)
            losses.append(F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item())
        model.train()
        return sum(losses) / len(losses)

    curve = [(0, evaluate(train_data), evaluate(val_data))]
    start = time.time()
    for step in range(1, cfg.steps + 1):
        for group in opt.param_groups:
            group["lr"] = lr_at(step - 1)
        x, y = batches(train_data, cfg, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % cfg.eval_every == 0 or step == cfg.steps:
            curve.append((step, evaluate(train_data), evaluate(val_data)))
            if verbose:
                s, tr, va = curve[-1]
                print(f"step {s:5d}  train {tr:.3f}  val {va:.3f}  ({time.time() - start:.0f}s)")
    return model, curve


def write_svg(curve: list[tuple[int, float, float]], path: Path) -> None:
    """A dependency-free line chart of train and validation loss."""
    w, h, pad = 560, 300, 44
    max_step = curve[-1][0]
    lo, hi = 1.0, math.ceil(max(max(c[1], c[2]) for c in curve))

    def xy(step: int, loss: float) -> str:
        x = pad + (w - 2 * pad) * step / max_step
        y = h - pad - (h - 2 * pad) * (loss - lo) / (hi - lo)
        return f"{x:.1f},{y:.1f}"

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'font-family="sans-serif" font-size="12">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
    ]
    for tick in range(int(lo), int(hi) + 1):
        y = xy(0, tick).split(",")[1]
        lines.append(f'<line x1="{pad}" x2="{w - pad}" y1="{y}" y2="{y}" stroke="#ddd"/>')
        lines.append(f'<text x="{pad - 8}" y="{y}" text-anchor="end" dy="4">{tick}</text>')
    for s in range(0, max_step + 1, max(1, max_step // 5)):
        x = xy(s, lo).split(",")[0]
        lines.append(f'<text x="{x}" y="{h - pad + 18}" text-anchor="middle">{s}</text>')
    for idx, colour, name in ((1, "#2563eb", "train"), (2, "#dc2626", "validation")):
        pts = " ".join(xy(c[0], c[idx]) for c in curve)
        lines.append(f'<polyline points="{pts}" fill="none" stroke="{colour}" stroke-width="2"/>')
        ly = 20 + 16 * idx
        lines.append(
            f'<line x1="{w - 150}" x2="{w - 130}" y1="{ly}" y2="{ly}" '
            f'stroke="{colour}" stroke-width="2"/>'
        )
        lines.append(f'<text x="{w - 124}" y="{ly + 4}">{name}</text>')
    lines.append(f'<text x="{w / 2}" y="{h - 6}" text-anchor="middle">step</text>')
    lines.append(
        f'<text x="12" y="{h / 2}" transform="rotate(-90 12 {h / 2})" '
        'text-anchor="middle">cross-entropy (nats/char)</text>'
    )
    lines.append("</svg>")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    cfg = Config()
    start = time.time()
    model, curve = train(cfg)
    print(f"trained in {time.time() - start:.0f}s")
    _, stoi, chars = load_text()
    prompt = torch.tensor([[stoi[c] for c in "Shall I"]])
    torch.manual_seed(0)
    print("".join(chars[i] for i in model.generate(prompt, 300)[0].tolist()))
    write_svg(curve, Path(__file__).parent / "loss.svg")


if __name__ == "__main__":
    main()
