from tokenizers import Tokenizer as HFTokenizer
from tokenizers import decoders, models, normalizers, pre_tokenizers, trainers

SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]
PAD, UNK, BOS, EOS = 0, 1, 2, 3
MODEL_PATH = "data/processed/tokenizer.json"

def train(vocab_size=16000, min_frequency=2):

    token = HFTokenizer(models.BPE(unk_token="<unk>"))
    token.normalizer = normalizers.NFKC()
    token.pre_tokenizer = pre_tokenizers.Metaspace()
    token.decoder = decoders.Metaspace()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIALS,
        show_progress=True,
    )
    token.train(["data/processed/train.tr", "data/processed/train.en"], trainer)
    token.save(MODEL_PATH)

class Tokenizer:
    def __init__(self, path=MODEL_PATH):
        self.token = HFTokenizer.from_file(path)
        self.vocab_size = self.token.get_vocab_size()
        assert [self.token.token_to_id(t) for t in SPECIALS] == [PAD, UNK, BOS, EOS]

    def encode(self, text, add_bos=False, add_eos=False):
        ids = self.token.encode(text).ids
        if add_bos:
            ids = [BOS] + ids
        if add_eos:
            ids = ids + [EOS]
        return ids

    def tokens(self, text):
        return self.token.encode(text).tokens

    def encode_batch(self, texts):
        return [e.ids for e in self.token.encode_batch(texts)]

    def decode(self, ids):
        ids = [i for i in ids if i not in (PAD, BOS, EOS)]
        return self.token.decode(ids, skip_special_tokens=False)


if __name__ == "__main__":
    train()