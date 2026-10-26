import json
import os
import random
from datasets import load_dataset
from filters import clean_pairs, fix_turkish_mojibake, normalize
from langcheck import LangChecker

OUT_DIR = "data/processed"

TED2020 = "sentence-transformers/parallel-sentences-talks"
WIKIMATRIX = "sentence-transformers/parallel-sentences-wikimatrix"
CCMATRIX = "sentence-transformers/parallel-sentences-ccmatrix"
CCMATRIX_START = 1_000_000
CCMATRIX_END = 4_000_000

def pairs_of(split):
    return [(r["tr"], r["en"]) for r in split["translation"]]

def st_pairs(ds):
    """sentence-transformers parallel sets have the columns english / non_english."""
    return [(r["non_english"], r["english"]) for r in ds]

def load_ccmatrix():
    ds = load_dataset(CCMATRIX, "en-tr", split="train", streaming=True)
    return st_pairs(ds.skip(CCMATRIX_START).take(CCMATRIX_END - CCMATRIX_START))

def prep_eval(pairs):
    return [(fix_turkish_mojibake(normalize(tr)), normalize(en)) for tr, en in pairs]

def write_parallel(name, pairs):
    with open(f"{OUT_DIR}/{name}.tr", "w", encoding="utf-8", newline="\n") as f_tr, \
         open(f"{OUT_DIR}/{name}.en", "w", encoding="utf-8", newline="\n") as f_en:
        for tr, en in pairs:
            f_tr.write(tr + "\n")
            f_en.write(en + "\n")

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    wmt = load_dataset("wmt/wmt16", "tr-en")
    opus = load_dataset("Helsinki-NLP/opus-100", "en-tr")

    evals = {
        "valid": prep_eval(pairs_of(wmt["validation"])),
        "test_wmt": prep_eval(pairs_of(wmt["test"])),
        "test_opus": prep_eval(pairs_of(opus["test"])),
    }

    eval_sent = set()
    for split in (wmt["validation"], wmt["test"], opus["validation"], opus["test"]):
        for tr, en in pairs_of(split):
            eval_sent.add(normalize(tr))
            eval_sent.add(normalize(en))

    checker = LangChecker()
    stats, train = {}, []

    sources = [
        ("wmt16", lambda: pairs_of(wmt["train"])),
        ("opus100", lambda: pairs_of(opus["train"])),
        ("ted2020", lambda: st_pairs(load_dataset(TED2020, "en-tr", split="train"))),
        ("wikimatrix", lambda: st_pairs(load_dataset(WIKIMATRIX, "en-tr", split="train"))),
        ("ccmatrix", load_ccmatrix),
    ]
    for name, load in sources:
        kept, st = clean_pairs(load(), eval_sent, lang_check=checker.ok)
        stats[name] = dict(st)
        print(name, dict(st))
        train.extend(kept)

    before = len(train)
    train = list(dict.fromkeys(train))         
    stats["cross_source_duplicates"] = before - len(train)
    random.Random(42).shuffle(train)

    write_parallel("train", train)
    for name, pairs in evals.items():
        write_parallel(name, pairs)

    stats["final"] = {"train": len(train), **{k: len(v) for k, v in evals.items()}}
    with open(f"{OUT_DIR}/stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    print(stats["final"])


if __name__ == "__main__":
    main()