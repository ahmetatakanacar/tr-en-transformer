# tr-en-transformer

"Attention Is All You Need" makalesindeki encoder–decoder Transformer ile Türkçeden İngilizceye
makine çevirisi. Model tek bir RTX 4060 Ti üzerinde sıfırdan eğitildi ve FastAPI ile web
uygulamasına dönüştürüldü.

**newstest2016: 26,1 BLEU / 52,2 chrF++** (ışın araması k = 4, 60 milyon parametre, 4,4 milyon cümle çifti)

```
TR  Merhaba ben Atakan. Yazılım mühendisliği öğrencisiyim. Bu benim NLP projem.
EN  Hi, I'm Atakan. I'm a software engineering student. This is my NLP project.
```

![Web arayüzü](images/translate.png)

## Sonuçlar

| Test seti | Alan | BLEU | chrF++ |
|---|---|---|---|
| newsdev2016 (doğrulama) | haber | 28,58 | 54,03 |
| newstest2016 | haber | 26,14 | 52,16 |
| newstest2016, küçük harfli girdi | haber | 25,39 | 51,63 |
| OPUS-100 test | altyazı, karışık | 25,38 | 45,10 |

Skorlar sacreBLEU ile, ışın araması (k = 4) kullanılarak hesaplandı.

### Gelişim

| Sürüm | Değişiklik | newstest2016 |
|---|---|---|
| v1 | 1,08M cümle çifti (WMT16 + OPUS-100), 16 bin parçalık sözlük | 20,26 |
| v2 | Türkçe cümlelerin %15'inin küçük harfli kopyası | 20,33 |
| v3 | İsim içeren cümlelerin küçük harfli kopyası | 20,58 |
| v4 | 4,4M cümle çifti (+ TED2020, WikiMatrix, CCMatrix), 32 bin parçalık sözlük | 25,89 |
| **v5** | v4'ün 4 epoch daha eğitilmesi | **26,14** |

- **Küçük harf artırması:** ilk model küçük harfle yazılan cümlelerde 4,7 BLEU kaybediyordu.
  Türkçe cümlelerin küçük harfli kopyalarını eklemek bu farkı 0,75 BLEU'ya indirdi.
- **Daha fazla veri:** veriyi dört katına çıkarmak en büyük kazancı sağladı (+5,3 BLEU).
- **Işın araması**, en olası kelimeyi seçen greedy çözümlemeye göre +0,1 ile +0,6 BLEU getiriyor.

## Model

| | |
|---|---|
| Mimari | Transformer-base, PyTorch `nn.Transformer` |
| Katmanlar | 6 encoder + 6 decoder, d_model 512, 8 head, FFN 2048 |
| Normalizasyon | Pre-LN (makaledeki Post-LN'e göre daha kararlı eğitim) |
| Pozisyon | sinüs tabanlı pozisyon kodlaması |
| Sözlük | Türkçe ve İngilizce için ortak 32 bin parçalık BPE, paylaşılan embedding ağırlıkları |
| Parametre | 60,5 milyon |

## Veri

| Kaynak | Alan | Ham | Temizlik sonrası |
|---|---|---|---|
| WMT16 TR-EN | haber | 205.756 | 202.918 |
| OPUS-100 | altyazı, karışık | 1.000.000 | 882.131 |
| TED2020 | konuşma | 367.612 | 365.153 |
| WikiMatrix | Vikipedi | 84.501 | 84.190 |
| CCMatrix (1M–4M arası satırlar) | web | 3.000.000 | 2.909.850 |
| **Toplam** | | | **4.428.367** |

Temizlik adımları: Unicode ve tırnak normalizasyonu, bozuk Türkçe karakterlerin onarımı
(`Baþlangýç` → `Başlangıç`), boş ve aynı cümlelerin, uzunluk oranı tutmayan çiftlerin,
tekrarların ve test setlerinde geçen cümlelerin atılması, fastText ile dil kontrolü.

## Eğitim

| | |
|---|---|
| Batch | adım başına yaklaşık 24 bin token, uzunluğa göre gruplanmış |
| Optimizer | Adam, 4.000 adım warmup'lı Noam öğrenme oranı |
| Düzenlileştirme | label smoothing 0,1, dropout 0,1 |
| Hassasiyet | bfloat16 |
| Süre | v4 yaklaşık 7 saat, v5 yaklaşık 4 saat daha (RTX 4060 Ti 16 GB) |

## Çalıştırma

Model ağırlıkları repoda bulunmuyor. Uygulamayı çalıştırmak için önce modeli eğitmeniz gerekiyor.

### Kurulum

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Modeli eğitme

```bash
python data/prepare.py          # 5 kaynağı indir, temizle, birleştir
python tokenizer.py             # 32 bin parçalık BPE tokenizer'ı eğit
python -m data.encode           # token'lara çevir, küçük harfli kopyaları ekle
python train.py                 # 7 epoch eğit
python evaluate.py              # BLEU ve chrF++ ölçümü
```

`data/prepare.py`, fastText dil modelini `data/raw/lid.176.ftz` konumunda bekler
([indir](https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz)).
`train.py` v4 düzeyinde bir model üretir. Final model bunun üzerine 4 epoch daha eğitildi.

### Web uygulaması

Eğitim bitince model `checkpoints/model.pt`, tokenizer `data/processed/tokenizer.json`
konumunda olur ve uygulama bu ikisini kullanır:

```bash
uvicorn app:app
```

http://localhost:8000 adresini açın.

![Örnek cümleler](images/examples.png)

### Testler

```bash
python -m pytest
```

Testler küçük bir modelle çalışır, GPU ya da eğitilmiş model gerektirmez.

## Proje yapısı

```
data/
  prepare.py      veriyi indirir, temizler, birleştirir
  filters.py      temizlik filtreleri
  langcheck.py    fastText ile dil kontrolü
  encode.py       metni token dizilerine çevirir
  loader.py       uzunluğa göre gruplanmış batch'ler
tokenizer.py      ortak BPE tokenizer
model.py          encoder–decoder Transformer
decode.py         greedy ve ışın araması
train.py          eğitim döngüsü
average_checkpoints.py  son epoch'ların ortalaması (isteğe bağlı)
evaluate.py       BLEU / chrF++ ölçümü
translate.py      çeviri fonksiyonu
app.py            FastAPI servisi
static/           web arayüzü
images/           README görselleri
results/          eğitim eğrileri ve test çevirileri
tests/            testler
```

## Kaynaklar

- Vaswani vd., 2017. *Attention Is All You Need.*
- Veri: [WMT16](https://www.statmt.org/wmt16/), [OPUS-100](https://huggingface.co/datasets/Helsinki-NLP/opus-100),
  TED2020, WikiMatrix ve CCMatrix ([OPUS](https://opus.nlpl.eu/) ve
  [sentence-transformers](https://huggingface.co/sentence-transformers) üzerinden)
