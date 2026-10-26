import re
import torch

from data.filters import fix_turkish_mojibake, normalize
from decode import beam_search, greedy_decode
from model import TranslationTransformer
from tokenizer import Tokenizer

device = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_PATH = "checkpoints/model.pt"                 # written by train.py
TOKENIZER_PATH = "data/processed/tokenizer.json"    # written by tokenizer.py

tokenizer = Tokenizer(TOKENIZER_PATH)
model = TranslationTransformer(vocab_size=tokenizer.vocab_size).to(device)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

_TR_UPPER = {"i": "İ", "ı": "I"}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def capitalize(sentence):
    first = sentence[0]
    return _TR_UPPER.get(first, first.upper()) + sentence[1:]


def split_sentences(text):
    return [s for s in _SENTENCE_END.split(text) if s]


def translate_sentence(sentence, beam_size=4):
    ids = tokenizer.encode(sentence, add_eos=True)
    src = torch.tensor([ids], device=device)

    
    with torch.inference_mode(), torch.autocast(device_type=device, dtype=torch.bfloat16,
                                                 enabled=device == "cuda"):
        if beam_size == 1:
            out = greedy_decode(model, src)[0].tolist()
        else:
            out = beam_search(model, src, beam_size)
    return tokenizer.decode(out)


def translate(text, beam_size=4):
    lines = []
    for line in text.splitlines():
        line = fix_turkish_mojibake(normalize(line))
        sentences = [capitalize(s) for s in split_sentences(line)]
        lines.append(" ".join(translate_sentence(s, beam_size) for s in sentences))
    return "\n".join(lines).strip()


if __name__ == "__main__":
    print("Turkish sentence (empty line to quit)")
    while True:
        text = input("TR> ").strip()
        if not text:
            break
        print("  greedy :", translate(text, beam_size=1))
        print("  beam 4 :", translate(text, beam_size=4))