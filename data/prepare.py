import json
import os
import random
from datasets import load_dataset
from filters import clean_pairs, fix_turkish_mojibake, normalize
from langcheck import LangChecker

OUT_DIR = "data/processed"

def pairs_of(split):
    return [(r["tr"], r["en"]) for r in split["translation"]]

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
    for name, split in (("wmt16", wmt["train"]), ("opus100", opus["train"])):
        kept, st = clean_pairs(pairs_of(split), eval_sent, lang_check=checker.ok)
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