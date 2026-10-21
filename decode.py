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