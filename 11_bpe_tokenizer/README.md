# Byte-pair encoding (BPE) tokenizer

Learns a subword vocabulary by repeatedly merging the most frequent adjacent pair of tokens,
starting from the 256 raw bytes, so any string can be encoded and no input is unknown.

**Maths.** Training: count every adjacent pair `(a, b)` over the corpus, add token
`ab` for the most frequent pair, replace it everywhere, repeat until the vocabulary is full.
Encoding: apply the learned merges in the order they were learned. Decoding: concatenate each
token's bytes and decode as UTF-8.

**Shapes.** `encode: str -> list[int]`, `decode: list[int] -> str`; ids `< vocab_size`.

**Pitfalls.**
- Encode by *merge rank*, not by greedy longest match; the two give different tokens.
- Break ties deterministically, or two training runs give two vocabularies.
- Pre-split text (here: words with a leading space, digits, punctuation) so merges never glue
  a word to the space or punctuation after it.
- A single token can hold part of a multi-byte character; decode the joined bytes, not
  token by token.

Tests: a hand-worked merge sequence, round trips on seen and unseen text (accents, CJK,
emoji, whitespace), compression, chunk boundaries and determinism.
