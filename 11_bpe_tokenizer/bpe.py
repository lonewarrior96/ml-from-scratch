"""Byte-level byte-pair encoding: train merges, encode, decode."""

import re
from collections import Counter

Pair = tuple[int, int]

# Split into runs of letters, digits, other symbols and whitespace, each with an optional
# leading space, so merges never join a word with the space or punctuation after it.
_CHUNK = re.compile(r" ?[^\W\d_]+| ?\d+| ?[^\s\w]+|\s+(?!\S)|\s+")


def _pair_counts(chunks: dict[tuple[int, ...], int]) -> Counter[Pair]:
    counts: Counter[Pair] = Counter()
    for ids, freq in chunks.items():
        for pair in zip(ids, ids[1:], strict=False):
            counts[pair] += freq
    return counts


def _merge(ids: tuple[int, ...] | list[int], pair: Pair, new_id: int) -> list[int]:
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, split: bool = True) -> None:
        self.split = split
        self.merges: dict[Pair, int] = {}  # pair -> new id; insertion order = merge rank
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}

    def _chunks(self, text: str) -> list[str]:
        return _CHUNK.findall(text) if self.split else [text]

    def train(self, text: str, vocab_size: int) -> None:
        """Learn ``vocab_size - 256`` merges. Ties go to the smallest pair of ids."""
        chunks = Counter(tuple(c.encode("utf-8")) for c in self._chunks(text))
        while len(self.vocab) < vocab_size:
            counts = _pair_counts(chunks)
            if not counts:
                break
            best = max(counts.items(), key=lambda kv: (kv[1], (-kv[0][0], -kv[0][1])))[0]
            new_id = len(self.vocab)
            self.merges[best] = new_id
            self.vocab[new_id] = self.vocab[best[0]] + self.vocab[best[1]]
            merged: Counter[tuple[int, ...]] = Counter()
            for ids, freq in chunks.items():
                merged[tuple(_merge(ids, best, new_id))] += freq
            chunks = merged

    def _encode_chunk(self, ids: list[int]) -> list[int]:
        while len(ids) > 1:
            # Apply the earliest-learned merge present; that is the order training used.
            pair = min(zip(ids, ids[1:], strict=False), key=lambda p: self.merges.get(p, 1 << 62))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._chunks(text):
            out.extend(self._encode_chunk(list(chunk.encode("utf-8"))))
        return out

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
