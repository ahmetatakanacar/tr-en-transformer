import pytest
import torch
from decode import beam_search, greedy_decode
from model import TranslationTransformer
from tokenizer import BOS, EOS, PAD

def tiny_model(vocab_size=50, dropout=0.0):
    torch.manual_seed(0)
    return TranslationTransformer(vocab_size, d_model=32, n_heads=4, n_layers=2,
                                  d_ff=64, dropout=dropout)

def test_final_model_size():
    model = TranslationTransformer(vocab_size=32000)
    n_params = sum(p.numel() for p in model.parameters())
    assert n_params == 60_524_544
    assert model.out.weight is model.embed.weight

def test_output_shape():
    model = tiny_model().eval()
    src = torch.tensor([[5, 6, 7, EOS, PAD], [5, 6, 7, 8, EOS]])
    tgt_in = torch.tensor([[BOS, 9, 10], [BOS, 9, PAD]])
    assert model(src, tgt_in).shape == (2, 3, 50)

def test_decoder_cannot_see_the_future():
    model = tiny_model().eval()
    src = torch.tensor([[5, 6, 7, EOS]])
    tgt_in = torch.tensor([[BOS, 9, 10, 11]])
    changed = tgt_in.clone()
    changed[0, 3] = 30

    with torch.no_grad():
        before, after = model(src, tgt_in), model(src, changed)
    assert torch.allclose(before[0, :3], after[0, :3], atol=1e-5)
    assert not torch.allclose(before[0, 3], after[0, 3], atol=1e-5)

def test_source_padding_does_not_change_the_output():
    model = tiny_model().eval()
    src = torch.tensor([[5, 6, 7, EOS]])
    padded = torch.tensor([[5, 6, 7, EOS, PAD, PAD, PAD]])
    tgt_in = torch.tensor([[BOS, 9, 10]])
    with torch.no_grad():
        assert torch.allclose(model(src, tgt_in), model(padded, tgt_in), atol=1e-5)


def test_beam_search_with_one_beam_equals_greedy():
    model = tiny_model().eval()
    src = torch.tensor([[5, 6, 7, 8, EOS]])
    greedy = greedy_decode(model, src, max_extra=10)[0].tolist()
    greedy = greedy[:greedy.index(EOS)] if EOS in greedy else greedy
    assert beam_search(model, src, beam_size=1, max_extra=10) == greedy

@pytest.mark.slow
def test_model_can_memorize_a_few_pairs():
    model = tiny_model(vocab_size=30)
    torch.manual_seed(1)
    src = torch.randint(4, 30, (8, 6))
    tgt = torch.randint(4, 30, (8, 6))
    src = torch.cat([src, torch.full((8, 1), EOS)], dim=1)
    tgt_in = torch.cat([torch.full((8, 1), BOS), tgt], dim=1)
    tgt_out = torch.cat([tgt, torch.full((8, 1), EOS)], dim=1)

    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=PAD)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    model.train()
    for _ in range(300):
        logits = model(src, tgt_in)
        loss = loss_fn(logits.reshape(-1, logits.size(-1)), tgt_out.reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05