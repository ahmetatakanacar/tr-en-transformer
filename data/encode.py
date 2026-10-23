import json
import numpy as np
from tokenizer import Tokenizer
import random
import re

DIR = "data/processed"
SPLITS = ["train", "valid", "test_wmt", "test_opus"]
MAX_TOKENS = 126  # + <bos>/<eos> = 128
LOWERCASE_RATIO = 0.15
SPLITS = ["train", "valid", "test_wmt", "test_opus", "test_wmt_lower"]
NAME_LOWERCASE_MAX = 250_000   # extra copies of sentences that likely contain a name
_MID_CAPITAL = re.compile(r"\s[A-ZÇĞİÖŞÜ]")

def lower_tr(text):
    return text.replace("İ", "i").replace("I", "ı").lower()

def read_lines(path):
    with open(path, encoding="utf-8") as f:
        return f.read().split("\n")[:-1]


def to_flat(seqs):
    lengths = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=len(seqs))
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    flat = np.fromiter((t for s in seqs for t in s), dtype=np.uint16, count=int(offsets[-1]))
    return flat, offsets


def main():
    tok = Tokenizer()
    stats = {}
    for split in SPLITS:
        tr = read_lines(f"{DIR}/{split}.tr")
        en = read_lines(f"{DIR}/{split}.en")
        if split == "train":  # teach the model that names can be typed in lowercase
            rng = random.Random(42)
            picked = set(rng.sample(range(len(tr)), int(len(tr) * LOWERCASE_RATIO)))
            with_names = [i for i in range(len(tr)) if _MID_CAPITAL.search(tr[i]) and i not in picked]
            picked |= set(rng.sample(with_names, min(len(with_names), NAME_LOWERCASE_MAX)))
            picked = sorted(picked)
            tr = tr + [lower_tr(tr[i]) for i in picked]
            en = en + [en[i] for i in picked]
            stats["train_lowercased_copies"] = len(picked)
        src, tgt = tok.encode_batch(tr), tok.encode_batch(en)

        if split == "train":
            keep = [i for i in range(len(src))
                    if len(src[i]) <= MAX_TOKENS and len(tgt[i]) <= MAX_TOKENS]
            stats["train_dropped_too_long"] = len(src) - len(keep)
            src = [src[i] for i in keep]
            tgt = [tgt[i] for i in keep]

        for side, seqs in (("src", src), ("tgt", tgt)):
            flat, offsets = to_flat(seqs)
            np.save(f"{DIR}/{split}.{side}.npy", flat)
            np.save(f"{DIR}/{split}.{side}.idx.npy", offsets)

        stats[split] = {
            "pairs": len(src),
            "src_tokens": int(sum(map(len, src))),
            "tgt_tokens": int(sum(map(len, tgt))),
            "max_src": max(map(len, src)),
            "max_tgt": max(map(len, tgt)),
        }
        print(split, stats[split])

    print("train_dropped_too_long:", stats["train_dropped_too_long"])
    with open(f"{DIR}/token_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)


if __name__ == "__main__":
    main()