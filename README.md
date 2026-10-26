# tr-en-transformer

Turkish → English machine translation with the encoder–decoder Transformer from
"Attention Is All You Need". The model was trained from scratch on a single RTX 4060 Ti and
served as a web app with FastAPI.

**newstest2016: 26.1 BLEU / 52.2 chrF++** (beam search k = 4, 60M parameters, 4.4M sentence pairs)

```
TR  Merhaba ben Atakan. Yazılım mühendisliği öğrencisiyim. Bu benim NLP projem.
EN  Hi, I'm Atakan. I'm a software engineering student. This is my NLP project.
```

![Web interface](images/translate.png)

## Results

| Test set | Domain | BLEU | chrF++ |
|---|---|---|---|
| newsdev2016 (validation) | news | 28.58 | 54.03 |
| newstest2016 | news | 26.14 | 52.16 |
| newstest2016, lowercased input | news | 25.39 | 51.63 |
| OPUS-100 test | subtitles, mixed | 25.38 | 45.10 |

Scores are computed with sacreBLEU using beam search (k = 4).

### Progress

| Version | Change | newstest2016 |
|---|---|---|
| v1 | 1.08M sentence pairs (WMT16 + OPUS-100), 16k vocabulary | 20.26 |
| v2 | lowercased copies of 15% of the Turkish sentences | 20.33 |
| v3 | lowercased copies of sentences that contain names | 20.58 |
| v4 | 4.4M sentence pairs (+ TED2020, WikiMatrix, CCMatrix), 32k vocabulary | 25.89 |
| **v5** | v4 trained for 4 more epochs | **26.14** |

- **Lowercase augmentation:** the first model lost 4.7 BLEU on sentences typed in lowercase.
  Adding lowercased copies of Turkish sentences reduced the gap to 0.75 BLEU.
- **More data:** four times more data gave the largest gain (+5.3 BLEU).
- **Beam search** adds +0.1 to +0.6 BLEU over greedy decoding, which always picks the most
  likely word.

## Model

| | |
|---|---|
| Architecture | Transformer-base, PyTorch `nn.Transformer` |
| Layers | 6 encoder + 6 decoder, d_model 512, 8 heads, FFN 2048 |
| Normalization | Pre-LN (more stable training than the paper's Post-LN) |
| Positions | sinusoidal positional encoding |
| Vocabulary | one shared 32k BPE vocabulary for Turkish and English, tied embedding weights |
| Parameters | 60.5M |

## Data

| Source | Domain | Raw | After cleaning |
|---|---|---|---|
| WMT16 TR-EN | news | 205,756 | 202,918 |
| OPUS-100 | subtitles, mixed | 1,000,000 | 882,131 |
| TED2020 | talks | 367,612 | 365,153 |
| WikiMatrix | Wikipedia | 84,501 | 84,190 |
| CCMatrix (rows 1M–4M) | web | 3,000,000 | 2,909,850 |
| **Total** | | | **4,428,367** |

Cleaning steps: Unicode and quote normalization, repair of broken Turkish characters
(`Baþlangýç` → `Başlangıç`), removal of empty and identical pairs, pairs with a mismatched
length ratio, duplicates and sentences that appear in the test sets, and a language check
with fastText.

## Training

| | |
|---|---|
| Batch | about 24k tokens per step, grouped by length |
| Optimizer | Adam with the Noam learning-rate schedule, 4,000 warmup steps |
| Regularization | label smoothing 0.1, dropout 0.1 |
| Precision | bfloat16 |
| Time | about 7 hours for v4, 4 more hours for v5 (RTX 4060 Ti 16 GB) |

## Running it

The model weights are not included in the repository. To run the app, train the model first.

### Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Training the model

```bash
python data/prepare.py          # download, clean and merge the 5 sources
python tokenizer.py             # train the 32k BPE tokenizer
python -m data.encode           # tokenize and add the lowercased copies
python train.py                 # train for 7 epochs
python evaluate.py              # BLEU and chrF++
```

`data/prepare.py` expects fastText's language ID model at `data/raw/lid.176.ftz`
([download](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz)).
`train.py` produces a model at the v4 level. The final model was trained for 4 more epochs
on top of it.

### Web app

After training, the model is at `checkpoints/model.pt` and the tokenizer at
`data/processed/tokenizer.json`, and the app uses both:

```bash
uvicorn app:app
```

Open http://localhost:8000.

![Example sentences](images/examples.png)

### Tests

```bash
python -m pytest
```

The tests use a tiny model, so they need no GPU and no trained weights.

## Project structure

```
data/
  prepare.py      downloads, cleans and merges the data
  filters.py      cleaning filters
  langcheck.py    language check with fastText
  encode.py       turns text into token arrays
  loader.py       length-grouped batches
tokenizer.py      shared BPE tokenizer
model.py          encoder–decoder Transformer
decode.py         greedy decoding and beam search
train.py          training loop
average_checkpoints.py  average of the last epochs (optional)
evaluate.py       BLEU / chrF++ evaluation
translate.py      translation function
app.py            FastAPI service
static/           web interface
images/           README screenshots
results/          training curves and test set translations
tests/            tests
```

## References

- Vaswani et al., 2017. *Attention Is All You Need.*
- Data: [WMT16](https://www.statmt.org/wmt16/), [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100),
  TED2020, WikiMatrix and CCMatrix (via [OPUS](https://opus.nlpl.eu/) and
  [sentence-transformers](https://huggingface.co/sentence-transformers))
