import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from tokenizer import BOS, EOS, PAD

DIR = "data/processed"

class ParallelData(Dataset):

    def __init__(self, split):
        self.src = np.load(f"{DIR}/{split}.src.npy")
        self.src_idx = np.load(f"{DIR}/{split}.src.idx.npy")
        self.tgt = np.load(f"{DIR}/{split}.tgt.npy")
        self.tgt_idx = np.load(f"{DIR}/{split}.tgt.idx.npy")
        self.lengths = np.maximum(np.diff(self.src_idx), np.diff(self.tgt_idx)) + 1

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, i):
        src = self.src[self.src_idx[i]:self.src_idx[i + 1]]
        tgt = self.tgt[self.tgt_idx[i]:self.tgt_idx[i + 1]]
        return src, tgt

class TokenBatchSampler(Sampler):

    def __init__(self, lengths, max_tokens, shuffle=True, seed=42):
        self.lengths = lengths
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)
        self.batches = self._make_batches()

    def _make_batches(self):
        if self.shuffle:  # random order among sentences of equal length
            order = np.lexsort((self.rng.random(len(self.lengths)), self.lengths))
        else:
            order = np.argsort(self.lengths, kind="stable")
        batches, batch, max_len = [], [], 0
        for i in order:
            new_max = max(max_len, int(self.lengths[i]))
            if batch and new_max * (len(batch) + 1) > self.max_tokens:
                batches.append(batch)
                batch, new_max = [], int(self.lengths[i])
            batch.append(int(i))
            max_len = new_max
        if batch:
            batches.append(batch)
        return batches

    def __iter__(self):
        if self.shuffle:  # new grouping and new batch order every epoch
            self.batches = self._make_batches()
            self.rng.shuffle(self.batches)
        yield from self.batches

    def __len__(self):
        return len(self.batches)

def collate(batch):
    n = len(batch)
    s_len = max(len(s) for s, _ in batch) + 1
    t_len = max(len(t) for _, t in batch) + 1
    src = torch.full((n, s_len), PAD, dtype=torch.long)
    tgt_in = torch.full((n, t_len), PAD, dtype=torch.long)
    tgt_out = torch.full((n, t_len), PAD, dtype=torch.long)
    for b, (s, t) in enumerate(batch):
        s = torch.from_numpy(s.astype(np.int64))
        t = torch.from_numpy(t.astype(np.int64))
        src[b, :len(s)] = s
        src[b, len(s)] = EOS
        tgt_in[b, 0] = BOS
        tgt_in[b, 1:len(t) + 1] = t
        tgt_out[b, :len(t)] = t
        tgt_out[b, len(t)] = EOS
    return src, tgt_in, tgt_out

def make_loader(split, max_tokens, shuffle, num_workers=0):
    data = ParallelData(split)
    sampler = TokenBatchSampler(data.lengths, max_tokens, shuffle)
    return DataLoader(data, batch_sampler=sampler, collate_fn=collate,
                      num_workers=num_workers, pin_memory=True)