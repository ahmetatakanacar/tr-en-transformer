import numpy as np
from data.loader import TokenBatchSampler, collate
from tokenizer import BOS, EOS, PAD


def test_collate_builds_shifted_decoder_input_and_labels():
    batch = [
        (np.array([10, 11, 12], dtype=np.uint16), np.array([20, 21], dtype=np.uint16)),
        (np.array([13], dtype=np.uint16), np.array([22, 23, 24], dtype=np.uint16)),
    ]
    src, tgt_in, tgt_out = collate(batch)

    assert src.tolist() == [[10, 11, 12, EOS], [13, EOS, PAD, PAD]]
    assert tgt_in.tolist() == [[BOS, 20, 21, PAD], [BOS, 22, 23, 24]]
    assert tgt_out.tolist() == [[20, 21, EOS, PAD], [22, 23, 24, EOS]]
    assert tgt_in[1, 1:].tolist() == tgt_out[1, :-1].tolist()


def test_token_batches_cover_every_sentence_once_and_respect_the_budget():
    rng = np.random.default_rng(0)
    lengths = rng.integers(3, 129, size=2000)
    sampler = TokenBatchSampler(lengths, max_tokens=1024, shuffle=True)
    batches = list(iter(sampler))

    seen = sorted(i for batch in batches for i in batch)
    assert seen == list(range(len(lengths)))
    for batch in batches:
        assert len(batch) * lengths[batch].max() <= 1024
