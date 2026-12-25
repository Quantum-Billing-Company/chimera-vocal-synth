# The Arabic diacritizer: recipe

The model behind `public/data/arabic-diacritizer.bin`: what it reads, how it was
trained, and how to train it again. See [docs/arabic.md](../../docs/arabic.md) for how the front
end uses it.

## Files

| | |
|---|---|
| `common.py` | the character set and the 15 classes (shared with the Rust reader's order) |
| `train.py` | the model and its training loop |
| `export.py` | a checkpoint → the int8 file the engine reads, and the int8 model's test error |
| `der.py` | error rates on any voweled text, with and without case endings, for ours or CATT |
| `label_catt.py` | vowels plain text with CATT (how `data/fleurs-catt.txt` was made) |
| `catt_sample.py` | a seeded sample of CATT's own training text (tried, not shipped: see below) |
| `fetch-data.sh` | fetches the Tashkeela split into `data/` (checked against the sha256s below) |
| `data/` | the FLEURS lines (xz-compressed) and the licences; the fetched split lands here too |

## Data

The cleaned Tashkeela benchmark of Fadel, Tuffaha, Al-Jawarneh and Al-Ayyoub, "Arabic Text
Diacritization Using Deep Neural Networks" (2019), from
`github.com/AliOsm/arabic-text-diacritization` (`dataset/`, MIT licence, copied to
`data/LICENSE`): 50,000 training lines, 2,500 validation, 2,500 test, about 2.3 million words of
mostly classical text. `fetch-data.sh` downloads them unchanged (37 MB, not kept in git).

| File | Lines | sha256 of the uncompressed file |
|---|---|---|
| `train.txt` | 50,000 | `f8ce279b6788f6a4fd756075a087616c36d7803de46e48938e81c7d79cfcfcb5` |
| `val.txt` | 2,500 | `0fde23882c51fa41248324ff9a5e1cc2a921714389d7c3cba419fd5eeae9c710` |
| `test.txt` | 2,500 | `4e851ff836f0a178abb15d9f4a8bcf92748b77cc0d67030d9fae2fbe698baa12` |

### Modern text (CATT-voweled FLEURS)

Tashkeela is classical, and on modern news the run3 model got 13.7% of letters wrong. So the
shipped model also learns from a little modern text: the 1,419 distinct Arabic sentences of Google's
FLEURS (`ar_eg` train and dev transcripts, from Wikipedia-style FLoRes text; CC BY 4.0,
huggingface.co/datasets/google/fleurs), voweled by CATT's encoder-only model (Abjad AI,
Apache 2.0; the int8 ONNX export at huggingface.co/TigreGotico/catt-diacritizer) with
`label_catt.py`. Shuffled with seed 7, 150 were kept back (`fleurs-catt-heldout.txt`) and 1,269
train (`fleurs-catt.txt`). These marks are CATT's guesses, not a person's.

| File | Lines | sha256 of the uncompressed file |
|---|---|---|
| `fleurs-catt.txt` | 1,269 | `a3c4edd8a61ea3f209dd88a61441b0418f4fe5282d7c75b7942f6010a548676a` |
| `fleurs-catt-heldout.txt` | 150 | `95e2d81d495303e277ef0d8f7afbfc32349805e4dc49eeb15b144710169f8999` |


- **Input:** each character of a line with its marks removed (tatweel too): one of 37 Arabic
  letters (U+0621-063A, U+0641-064A, U+0671), a space, or "other" (punctuation, digits, Latin).
- **Output:** for each letter, one of 15 classes: nothing, fatha, damma, kasra, sukun, the three
  tanween, shadda alone, and shadda with each vowel or tanween. A letter carrying a mark the list
  can't hold keeps its first vowel; a non-letter is not scored.
- **Network:** a 32-wide character embedding, a two-layer bidirectional LSTM (hidden size per
  direction in the table below), a linear layer to the 15 classes.

## Training

```sh
pip install torch          # 2.16.0 was used, on CPU
tools/arabic-diacritizer/fetch-data.sh
xz -dk tools/arabic-diacritizer/data/fleurs-catt.txt.xz
python3 tools/arabic-diacritizer/train.py --out runs/run5 --hidden 192 --epochs 8 --seed 7 \
  --extra tools/arabic-diacritizer/data/fleurs-catt.txt --extra-repeat 10 --max-minutes 200
python3 tools/arabic-diacritizer/export.py runs/run5/best.pt \
  public/data/arabic-diacritizer.bin --data tools/arabic-diacritizer/data
```

run5 sees Tashkeela's training split once and the FLEURS lines ten times per epoch. ft1, shipped
before it, was run3 trained two more epochs on the same mix (`--init runs/run3/best.pt --epochs 2
--max-lr 1e-3`).

- Lines cut at spaces into pieces of at most 200 characters; batches of 64 pieces of similar
  length, shuffled by batch, seed 7 (Python's `random` and PyTorch's).
- Cross-entropy over letters, Adam, one-cycle learning rate up to 3e-3 (10% warm-up), gradient
  norm clipped at 1.0.
- The checkpoint with the lowest validation error is kept (`best.pt`).
- **Export:** every matrix quantized to int8 with one scale per row (symmetric); biases (the
  LSTM's two summed) stay f32. `export.py` re-scores the quantized model on the test split.

On four CPU cores an epoch takes about 5.5 minutes for the hidden-128 model with nothing else running (3-8 for hidden 96, depending on load).

## Results

Diacritic error rate (DER): the share of letters given the wrong class, case endings included.

| Run | Hidden | Weights | Epochs | Val DER (float) | Test DER (int8) | File |
|---|---|---|---|---|---|---|
| run1 | 96 | 326,735 | 6 | 4.18% | 4.23% | 342,388 bytes |
| run2 | 128 | 566,287 | 12 planned | stopped after 1 epoch (8.74%): too slow beside other jobs, restarted as run3 | | |
| run3 | 128 | 566,287 | 6 | 3.60% | 3.70% | 587,060 bytes |
| ft1 | 128 | 566,287 | run3 + 2 | 3.70% | 3.80% | 587,060 bytes |
| ft2 | 128 | 566,287 | ft1 + 1 | 3.75% | | 200,000 more Tashkeela lines from CATT's data (`catt_sample.py`) and the FLEURS lines 20 times: no better on modern text, not shipped |
| run5 (shipped) | 192 | 1,241,999 | 8 | 3.29% | 3.32% | 1,273,012 bytes |

Validation error by epoch, run1: 7.87, 5.76, 5.09, 4.52, 4.23, 4.18%; run3: 6.98, 5.08, 4.36,
3.95, 3.65, 3.60%; ft1: 3.85, 3.70%; run5: 6.93, 5.36, 4.52, 4.00, 3.61, 3.37, 3.29, 3.29%.
The float checkpoints (5 MB for run5) aren't kept in git; the recipe rebuilds them, seeded. On four CPU cores a run5 epoch takes about 8 minutes with nothing
else running.

### On modern text

`der.py` on text voweled by people, none of it trained on: the CATT benchmark (743 lines of
modern news and prose) and WikiNews (400 lines; Darwish et al. 2017), both from
github.com/abjadai/catt at 8d53304, `benchmarking/all_models_*_data/*_gt.txt`; and 30 everyday
sentences voweled for the speech checks (`docs/arabic.md`). Every letter is scored (a letter the
reference leaves bare counts as "nothing"), so these run higher than papers' DER, for every model
alike. Float checkpoints; CATT is the int8 ONNX encoder-only model, 21.6 MB.

| Model | CATT benchmark DER / without case endings | WikiNews DER / without case endings | 30 sentences DER | WikiNews word errors |
|---|---|---|---|---|
| run3 | 18.3% / 16.9% | 13.7% / 11.4% | 11.7% | 40.8% |
| ft1 | 14.8% / 13.8% | 10.2% / 7.6% | 10.5% | 34.0% |
| ft2 | 15.5% / 14.0% | 9.9% / 7.3% | 9.9% | 32.8% |
| run5 (shipped) | 14.0% / 13.0% | 8.9% / 6.2% | 9.9% | 30.4% |
| CATT-EO (int8) | 10.7% / 10.5% | 6.3% / 3.7% | 5.3% | 22.7% |

CATT's own training text (`dataset.zip`, 1.74 million lines) is mostly Tashkeela too, so its lead
is its size (a transformer of about 20 million weights) more than its data: 200,000 more of those
lines did nothing for ft2 on modern text, where 1,269 modern lines had cut WikiNews errors by a
quarter, and a wider LSTM (run5, twice the weights) cut them by another eighth. More modern voweled text, CATT-voweled, is the next step; a 21.6 MB model is too big to
load with the page.

Through the voice: the 20 speech sentences typed with no marks at all, rendered and read back by
Whisper medium, gave 25.3% word errors and 10.8% character errors through run3, 23.0% and 8.3%
through ft1, 23.0% and 9.7% through run5 (the same sentences typed with full tashkeel: 23.6% and
10.1%): on 20 sentences the recogniser can't tell ft1 from run5, which the text scores above can.

Read back by Whisper small after rendering (8 MSA sentences, male and female), plain text read
through run1 gave a word error of 61.5% and a character error of 27.5%, through run3 61.5% and
26.9%; the same sentences typed with full tashkeel give 61.5% and 24.3%. So most of what the
recogniser misses is the voice, not the marks.

Tashkeela is mostly classical, so the model's guesses still lean classical (العالم as the scholar
rather than the world), and case endings are its commonest error (about one in five on modern
text). The FLEURS lines are the only openly licensed modern text found so far; Tatoeba's Arabic
is behind a sign-in here, and Wikipedia's licence (CC BY-SA) would carry over to the data.
