import sys
import time
import torch
import sacrebleu
from data.loader import make_loader
from decode import beam_search, greedy_decode
from model import TranslationTransformer
from tokenizer import PAD, Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

MAX_TOKENS = 8192
SPLITS = ["valid", "test_wmt", "test_opus", "test_wmt_lower"]
BEAM_SIZES = [1, 4]

tokenizer = Tokenizer()

def read_lines(path):
    
    with open(path, encoding="utf-8") as f:
        return f.read().split("\n")[:-1]

def load_model(path):

    model = TranslationTransformer(vocab_size=tokenizer.vocab_size).to(device)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.eval()

def translate_split(model, split, beam_size=1):

    loader = make_loader(split, MAX_TOKENS, shuffle=False)
    # the loader is sorted by length, so put sources and references in the same order
    order = [i for batch in loader.batch_sampler for i in batch]
    all_srcs = read_lines(f"data/processed/{split}.tr")
    all_refs = read_lines(f"data/processed/{split}.en")
    srcs = [all_srcs[i] for i in order]
    refs = [all_refs[i] for i in order]

    hyps = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for src, _, _ in loader:
            src = src.to(device)
            if beam_size == 1:
                out = greedy_decode(model, src).tolist()
            else:
                out = [beam_search(model, row[row != PAD][None], beam_size) for row in src]
            hyps += [tokenizer.decode(ids) for ids in out]
    return srcs, hyps, refs


if __name__ == "__main__":

    path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/model_avg.pt"
    model = load_model(path)

    for beam_size in BEAM_SIZES:
        for split in SPLITS:
            start = time.time()
            srcs, hyps, refs = translate_split(model, split, beam_size)
            bleu = sacrebleu.corpus_bleu(hyps, [refs])
            chrf = sacrebleu.corpus_chrf(hyps, [refs], word_order=2)
            print(f"beam {beam_size} | {split:9s} | BLEU {bleu.score:.2f} | "
                  f"chrF++ {chrf.score:.2f} | {time.time() - start:.0f}s")

            with open(f"results/{split}_beam{beam_size}.tsv", "w", encoding="utf-8") as f:
                for s, h, r in zip(srcs, hyps, refs):
                    f.write(f"{s}\t{h}\t{r}\n")