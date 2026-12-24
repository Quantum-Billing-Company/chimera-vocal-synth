# The Arabic diacritizer: recipe

The model behind `crates/chimera/src/phonetics/arabic_diacritizer.bin`: what it reads, how it was
trained, and how to train it again. See [docs/arabic.md](../../docs/arabic.md) for how the front
end uses it.

## Files

| | |
|---|---|
| `common.py` | the character set and the 15 classes (shared with the Rust reader's order) |
| `train.py` | the model and its training loop |
| `export.py` | a checkpoint → the int8 file the engine reads, and the int8 model's test error |
| `data/` | the training data, xz-compressed, and its licence |
| `checkpoints/best.pt` | the checkpoint the shipped file was exported from (float weights) |

## Data

The cleaned Tashkeela benchmark of Fadel, Tuffaha, Al-Jawarneh and Al-Ayyoub, "Arabic Text
Diacritization Using Deep Neural Networks" (2019), from
`github.com/AliOsm/arabic-text-diacritization` (`dataset/`, MIT licence, copied to
`data/LICENSE`): 50,000 training lines, 2,500 validation, 2,500 test, about 2.3 million words of
mostly classical text. The files are stored unchanged, compressed with `xz -9`.

| File | Lines | sha256 of the uncompressed file |
|---|---|---|
| `train.txt` | 50,000 | `f8ce279b6788f6a4fd756075a087616c36d7803de46e48938e81c7d79cfcfcb5` |
| `val.txt` | 2,500 | `0fde23882c51fa41248324ff9a5e1cc2a921714389d7c3cba419fd5eeae9c710` |
| `test.txt` | 2,500 | `4e851ff836f0a178abb15d9f4a8bcf92748b77cc0d67030d9fae2fbe698baa12` |

## Model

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
python3 tools/arabic-diacritizer/train.py --out runs/run3 --hidden 128 --epochs 6 --seed 7
python3 tools/arabic-diacritizer/export.py runs/run3/best.pt \
  crates/chimera/src/phonetics/arabic_diacritizer.bin --data tools/arabic-diacritizer/data
```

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
| run3 (shipped) | 128 | 566,287 | 6 | 3.60% | 3.70% | 587,060 bytes |

Validation error by epoch, run1: 7.87, 5.76, 5.09, 4.52, 4.23, 4.18%; run3: 6.98, 5.08, 4.36,
3.95, 3.65, 3.60%. `checkpoints/best.pt` is run3's.

Read back by Whisper small after rendering (8 MSA sentences, male and female), plain text read
through run1 gave a word error of 61.5% and a character error of 27.5%, through run3 61.5% and
26.9%; the same sentences typed with full tashkeel give 61.5% and 24.3%. So most of what the
recogniser misses is the voice, not the marks.

The text is mostly classical, so the model's guesses lean classical (العالم as the scholar rather
than the world), and case endings are its commonest error. More modern, fully voweled text is the
way to better MSA; none with a licence that fits the repo was found.
