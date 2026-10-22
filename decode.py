import torch
from tokenizer import BOS, EOS, PAD

@torch.no_grad()
def greedy_decode(model, src, max_extra=50):

    memory, src_pad = model.encode(src)
    B = src.size(0)
    ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
    done = torch.zeros(B, dtype=torch.bool, device=src.device)
    for _ in range(src.size(1) + max_extra):
        nxt = model.decode(ys, memory, src_pad, last_only=True)[:, -1].argmax(-1)
        nxt = nxt.masked_fill(done, PAD)          
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        done |= nxt == EOS
        if done.all():
            break
    return ys[:, 1:]

@torch.no_grad()
def beam_search(model, src, beam_size=4, alpha=0.6, max_extra=50):
    """src: (1, S) one sentence. Returns the best ids without <bos>/<eos>."""
    memory, src_pad = model.encode(src)
    ys = torch.full((1, 1), BOS, dtype=torch.long, device=src.device)
    scores = torch.zeros(1, device=src.device)
    finished = []                                       

    for _ in range(src.size(1) + max_extra):
        
        k = ys.size(0)
        logits = model.decode(ys, memory.expand(k, -1, -1), src_pad.expand(k, -1), last_only=True)
        logp = logits[:, -1].float().log_softmax(-1)    # (k, V)
        vocab = logp.size(-1)
        top_scores, top_idx = (scores[:, None] + logp).view(-1).topk(2 * beam_size)

        alive, alive_scores = [], []
        for score, idx in zip(top_scores.tolist(), top_idx.tolist()):

            row, token = divmod(idx, vocab)
            if token == EOS:
                length = ys.size(1)                     
                finished.append((score / ((5 + length) / 6) ** alpha, ys[row, 1:].tolist()))
            else:
                alive.append((row, token))
                alive_scores.append(score)
            if len(alive) == beam_size:
                break
        if len(finished) >= beam_size:
            break

        rows = torch.tensor([r for r, _ in alive], device=src.device)
        tokens = torch.tensor([t for _, t in alive], device=src.device)
        ys = torch.cat([ys[rows], tokens[:, None]], dim=1)
        scores = torch.tensor(alive_scores, device=src.device)

    if not finished:                                    
        return ys[0, 1:].tolist()
    return max(finished)[1]