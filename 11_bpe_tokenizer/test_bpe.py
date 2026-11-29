from bpe import BPETokenizer

CORPUS = (
    "the cat sat on the mat. the dog sat on the log. "
    "a cat and a dog met on a mat and then they sat together. " * 20
)


def test_hand_worked_merges():
    # Counts in "aaabdaaabac": aa=4 -> merge 256. Then (a,b) and (256,a) tie at 2;
    # the smaller pair (97, 98) wins -> 257. Then (256, 257) = 2 -> 258.
    tok = BPETokenizer(split=False)
    tok.train("aaabdaaabac", vocab_size=259)
    assert list(tok.merges) == [(97, 97), (97, 98), (256, 257)]
    assert tok.vocab[258] == b"aaab"
    assert tok.encode("aaabdaaabac") == [258, ord("d"), 258, ord("a"), ord("c")]


def test_round_trip_on_training_and_unseen_text():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=320)
    for text in [CORPUS, "the cats sat on 12 mats!", "naïve café — 日本語 🙂", "", "  \n\t x"]:
        assert tok.decode(tok.encode(text)) == text


def test_compresses_training_text():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=320)
    assert len(tok.encode(CORPUS)) < 0.4 * len(CORPUS.encode())


def test_merges_do_not_cross_chunk_boundaries():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=320)
    for token in tok.vocab.values():
        text = token.decode("utf-8", errors="ignore")
        assert not (text.endswith(" ") and len(text.strip()) > 0)  # no "word " tokens


def test_encode_is_deterministic_and_uses_learned_tokens():
    tok = BPETokenizer()
    tok.train(CORPUS, vocab_size=300)
    ids = tok.encode(" the cat")
    assert ids == tok.encode(" the cat")
    assert all(i < 300 for i in ids) and any(i >= 256 for i in ids)
