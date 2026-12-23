# keyboard-acoustic

Educational tool for **keyboard acoustic side-channel recognition**: reconstruct the
text someone typed from a microphone recording of the keystrokes alone. The pipeline
segments individual key presses out of the audio, rejects release/noise sounds, classifies
each press with a model ensemble, and optionally recomposes the stream with a word
lexicon to fix neighbour-key confusions, drop noise peaks and restore missed presses.

> ## ⚠️ Legal / ethical use
> Use this **EXCLUSIVELY on your own equipment and your own recordings, with consent.**
> Recording or reconstructing another person's typing without their explicit consent is
> illegal in most jurisdictions and a serious violation of privacy. This project exists for
> **education and defensive security research** — understanding the side channel so it can be
> mitigated. Do not use it to attack anyone.

---

## What it does

Given a `.wav` of someone typing, the tool answers two questions, measured separately
because they are genuinely different problems:

- **Per-key accuracy** — of the key presses the segmenter *finds*, how many does the
  classifier label correctly? (a pure classification metric)
- **Blind char accuracy** — text reconstructed from audio **alone** (segment → detect
  press → classify → apply backspace/enter), compared to the keylogger ground truth by
  edit distance. This is the realistic end-to-end metric and is always lower, because it
  also pays for missed presses (deletions) and spurious peaks (insertions).

### Results (held-out sessions, same keyboard/user, unseen at training)

| Metric | Baseline (SVM) | Ensemble + char-trigram decode | Ensemble + lexicon decode |
|---|---|---|---|
| Per-key accuracy | 87.8% | 90.1% | 90.1% (same classifier) |
| Blind char accuracy | 79.4% | 81.5% | **91.0%** |

Numbers are a weighted average over three holdout sessions (`mix_01`, `val_01`, `val_02`).
The lexicon decoder's weights were tuned on the training sessions only (out-of-fold, with
the first version of the ensemble) and are unchanged since: 88.3% / 94.6% / 88.9% per session.
The first ensemble, trained without the spectral augmentation described under *Train*, scored
90.0% per key and 81.0% / 89.5% blind.
The binary press/non-press **detector** is what makes blind reconstruction viable at all:
it keeps ~98% of real presses while dropping ~95% of release/noise peaks, so the classifier
isn't labelling every door-click as a letter.

> **Cross-session vs within-session.** These numbers are *cross-session*: trained on some
> recordings, tested on different ones from the same keyboard/user. Published "~98%" figures
> are usually *within-session* (train and test drawn from the same recording) and are not
> comparable — cross-session is the harder, more honest setting.

---

## How it works

```
audio.wav
   │  band-pass 100–8000 Hz
   ▼
RMS envelope ──► MAD peak detection          (find candidate keystroke times)
   │
   ▼
25 ms windows (10 ms before the peak)         (short enough to not catch the next key)
   │
   ▼
log-mel spectrogram  (64 bands × 5 frames = 320 dims)
   │  StandardScaler
   ▼
binary detector  ──►  drop release / noise peaks   (optional, --detector)
   │
   ▼
ensemble classifier  (SVM-RBF + MLP + HistGradientBoosting, soft vote)
   │
   ▼
language-model decode                                 (optional)
   --lexicon   word lexicon + beam search; may skip a peak or add a missed press
   --decode    char-trigram + beam search, one key per peak (older, weaker)
   │
   ▼
reconstructed text
```

A 25 ms window is deliberate: at fast typing (<80 ms between keys) an 80 ms window caught
the *start of the next key* and confused neighbours. 25 ms covers the key's attack transient,
which is where the distinguishing information lives.

The **ensemble** beat a single bigger model — a CNN on the same log-mel features *overfit*
cross-session (0.78). The win is model diversity, not depth. The full experiment log is
kept locally in `reports/experiments.md`; `reports/` is gitignored, so it is not in the
repository.

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Run everything from the checkout with `python -m src.cli`. Installing the project as a
package (`pip install .`) is not supported: it would install no dependencies and no command.

## Quick demo (no microphone)

```bash
python scripts/demo.py
```

Generates synthetic sessions for 5 keys (a, s, d, f, g) in `demo_data/`, then runs prepare →
train (all 5 keys, `--min-samples 5`) → evaluate → predict on `examples/sample.wav`, which
should print a, s, d, f, g. The evaluate report goes to `demo_data/reports/`, so the real
`reports/` is left alone. Synthetic clicks are easy; the score says nothing about real audio.

---

## Full workflow (CLI)

All commands run as `python -m src.cli <command>`.

### 1. Record (needs a microphone + consent)

```bash
python -m src.cli record --output data/raw/session_10 --duration 60
```

`--duration` is the maximum: press **Esc** to stop earlier (Esc itself is not labelled).
**Ctrl-C** also stops and still saves what was recorded. `record` refuses a folder that
already holds `audio.wav` or `labels.csv`, so pick a new session name; `--overwrite`
replaces it.

Writes `labels.csv` (every press, from a keylogger), `keyup.csv` (every key release), and
`final_text.csv` (the resulting text after backspace/enter). These are **ground truth** —
the model only ever sees `audio.wav`. For older sessions without `final_text.csv`:
`python -m src.cli text --raw data/raw`.

### 2. Prepare (segment + align peaks with labels)

```bash
python -m src.cli prepare --raw data/raw --out data/processed
```

### 3. Train

```bash
python -m src.cli train --data data/processed --model models/baseline.joblib --final
```

Each window is also presented shifted by ±2.5 ms during training (the peak position has a
few-ms imprecision); worth ~1 point. `--no-augment` turns it off and trains ~10× faster.
`--final` retrains the saved model on *all* data after measuring on a 20% validation split —
for an honest number, use a separate session via `evaluate --holdout` or `compare`.

The current best classifier is the ensemble at `models/ensemble_trio.joblib`. `compare`,
`predict`, and `evaluate` load it transparently (via `ensemble.load_any`), so it drops into
the pipeline wherever a plain model would go. It has its own training script, which fits
the three members on all windows of the processed folder (about 15 minutes on ~8400 windows):

```bash
python scripts/train_ensemble.py --data data/processed --out models/ensemble_trio.joblib
```

It refuses to replace an existing model unless `--overwrite` is given.

Besides the ±2.5 ms shifts, the SVM and the MLP are trained on features with a random smooth
gain curve over the mel bands (`--eq-db`, 4.3 dB RMS), and the MLP member is a vote of five
networks (`--mlp-bag`). The average spectrum of a key press differs between recording sessions
by 0.5–3.5 dB, smoothly in frequency (microphone position), and the curve teaches the models
to tolerate that. With each training session held out in turn (sessions 06–09), per-key
accuracy went from 82.2% to 84.6%; on the holdout sessions, which sound like the training
ones, per-key accuracy is unchanged and the reconstructed text gained 1.5 points.
`--eq-db 0 --mlp-bag 1` trains the first version.

Models, detectors and `windows.npz` files record the signal settings of `config.py`
(sample rate, window length, band-pass, envelope) and are refused once those settings change.
Models saved before this have no such record: the first one loaded prints a warning
(`modelul nu are signal_config_ ...`), and retraining adds the record. An older
`windows.npz` is only checked for its window length; re-running `prepare` adds the record.

### 4. Train the press/non-press detector

```bash
python -m src.cli detector --raw data/raw --out models/detector.joblib
```

The key classifier receives a peak for every press **and** every release/noise, and will
label them all. This binary detector (gradient boosting on MFCC + relative level + timing to
neighbours) throws out the non-press peaks before classification. Essential on unlabelled audio.

### 5. Evaluate (writes `reports/`)

`--data` is a *processed* folder (`windows.npz`), so a held-out session is prepared into its
own folder first. Always pass `--out` here: without it `prepare` overwrites
`data/processed`, the training set.

```bash
python -m src.cli prepare --raw data/holdout/val_01 --out data/processed_val_01
python -m src.cli evaluate --model models/ensemble_trio.joblib --data data/processed_val_01 --holdout
```

Without `--holdout`, `evaluate` re-creates the 20% validation split of `train`. Models saved
by `train` remember a fingerprint of the windows they were split from and refuse a
`windows.npz` that changed since; ensembles and older models have none, so `evaluate` warns
that the split may overlap their training data and the score may be inflated.

### 6. Predict on a new audio file

```bash
python -m src.cli predict --model models/ensemble_trio.joblib \
    --detector models/detector.joblib --decode --audio data/holdout/mix_01/audio.wav
```

Point `--audio` at a real recording of the same keyboard. `examples/sample.wav` (made by
`examples/make_sample.py`, not in git) holds 5 synthetic clicks: it only suits the demo model
`demo_data/model.joblib`, and the real models print `Nicio apăsare detectată.` on it.

`--decode` recomposes the key stream with a char-trigram language model (beam search over
the acoustic probabilities), `--lam` weights it (default 0.6). The language model is trained
on the text of the sessions in `data/raw`, so `--decode` stops with an error when there is
none. `--lexicon` uses the stronger word-level decoder instead (next section).

### Decoding with a lexicon

The word-level decoder needs frequency word lists, one `word count` pair per line, in
`data/lexicon/` (not in the repo). The results above use the Romanian and English 50k lists
from [hermitdave/FrequencyWords](https://github.com/hermitdave/FrequencyWords) (CC BY-SA 4.0):

```bash
mkdir -p data/lexicon
base=https://raw.githubusercontent.com/hermitdave/FrequencyWords/master/content/2018
curl -L -o data/lexicon/ro_50k.txt $base/ro/ro_50k.txt
curl -L -o data/lexicon/en_50k.txt $base/en/en_50k.txt
```

```bash
python -m src.cli predict --model models/ensemble_trio.joblib \
    --detector models/detector.joblib --lexicon --audio data/holdout/mix_01/audio.wav
```

`--lexicon` alone loads every `*.txt` in `data/lexicon/`; `--lexicon ro_50k.txt en_50k.txt`
picks files. Each name is taken as a path first and, if no such file exists, looked up in
`data/lexicon/`; a folder stands for every `*.txt` in it. Diacritics are stripped (the key
stream has none) and each list is normalised before mixing, so add one list per language you
type in.

The char-trigram model for out-of-lexicon words is trained on the text of the sessions in
`data/raw`; without any, a warning is printed and those words get a uniform score per letter.
`--decode` and `--lam` are ignored together with `--lexicon`. Keys that the decoder adds
without an audio peak are printed with a `+` and no confidence.

What it does differently from `--decode`:

- Scores whole words against the lexicon, so a doubtful key is settled by the word it sits in.
- Reads the detector's probability per peak instead of a hard cut (threshold 0.05 instead of
  0.6) and may **skip** a peak that fits no word: releases and noise.
- May **add** a letter or space that has no peak: a press the segmenter missed.
- Words outside the lexicon (names, typos) stay possible at a fixed penalty, scored by the
  char-trigram model. Short out-of-lexicon tokens close to a frequent word can still be
  rewritten into it, or lose or gain a letter, more so without `--detector`.

It also works without `--detector` (85.9% blind on the holdout, against 40.4% for `--decode`
without a detector), since it decides by itself which peaks are presses.

### 7. Compare: real text vs text reconstructed from audio

```bash
python -m src.cli compare --model models/ensemble_trio.joblib \
    --detector models/detector.joblib --decode --session data/holdout/mix_01
```

Writes `predicted_text.csv`, `keys_vs_pred.csv`, and `text_vs_model.txt` into the session
folder. `--session` accepts a single session or a folder of sessions (e.g. `data/raw`). Replace
`--decode` with `--lexicon` for the word-level decoder.
Prints per-session per-key, known-times, and blind accuracy.

---

## Unknown keyboard: unsupervised decoding (experimental)

Everything above needs labelled presses from the keyboard it listens to. `src/unsup.py`
tries the other way: text from a recording alone, with no labels and no trained model,
using only the word lists in `data/lexicon/`.

```bash
python scripts/unsupervised_decode.py --audio data/holdout/val_01/audio.wav
python scripts/unsupervised_decode.py --audio rec.wav --labels labels.csv   # also scores it
```

How it works:

1. **Similarity.** Peaks are compared by the cross-correlation of their low-band waveforms
   (best lag within 4 ms). This keeps the phase, which log-mel features drop: a peak's
   nearest neighbour is the same key about 80% of the time on this keyboard, against about
   60% with log-mel.
2. **Presses.** Peaks are clustered on that similarity, clusters are ranked by how much
   louder their peaks are than the peaks around them, and the quiet tail (releases, noise)
   is cut at the point where the word-length structure of the stream makes its largest jump.
3. **Space.** An HMM that knows only how long words are learns which clusters are the
   space bar.
4. **Letters.** EM over the lexicon learns which cluster is which letter: what stands
   between two spaces must be a word of that length.
5. **Refinement.** Each peak takes the votes of its nearest neighbours, and a word-level
   forward-backward (spaces inferred again each round) corrects them. The language is the
   lexicon that explains the recording best.

Measured with the labels hidden (they only score the output), audio in, text out:

| recording | length | what was typed | characters right | keys right |
|---|---|---|---|---|
| val_01 | 3 min | common English words | 72.6% | 78.3% |
| session_09 | 5 min | Romanian sentences, names, some key drills | 55.2% | 63.1% |
| session_08 | 5 min | Romanian pangrams and rare-letter words | 43.2% | 51.1% |
| val_02 | 3 min | Romanian words, then English words | 33.2% | 37.0% |
| session_07 | 6 min | pangrams and random letter groups | 21.9% | 27.9% |
| session_06 | 5 min | fast Romanian sentences | 13.9% | 22.8% |
| mix_01 | 1.5 min | too short | 24.0% | 5.9% |

"Keys right" is over the presses it found. A text that is plain wrong still scores 20-25%
of characters, because spaces and frequent letters line up by chance, so only the first
three rows count as working. The trained path gets 91.0% on the three holdout recordings.

On five other keyboards (the first five typists tried from the public SKAID set, about
five minutes of an English e-mail each), given where the presses are but not which keys
they are, steps 3-5 name 75-90% of the keys (82% on average; 88% of the letters and
spaces), and the text reads. From the audio alone it does much worse there: the default
segmenter finds only 55-75% of the presses in those recordings (about 25% of characters
right on the two tried), and with `segment2` one recording reached 63%. What holds it back on
another keyboard is finding the presses, not naming them.

What it needs and what it does not do:

- Several minutes of ordinary text in a language that has a list in `data/lexicon/`.
  Random strings, passwords and key drills give it nothing to hold on to.
- Nearly every press found: a missed press or a stray peak spoils the word it falls in.
  Step 2 is a heuristic and the weakest part; when it lets non-press peaks through, the
  text is wrong while the printed likelihood gain can still look fair (0.2). A gain near 0
  does mean nothing was found.
- Backspace, shift, digits and punctuation are not modelled.
- It takes 3-13 minutes per recording on a laptop.


## Tests

```bash
pytest tests/ -v
```

## Project layout

```
src/
  record.py      capture audio + keylogger labels
  segment.py     band-pass → envelope → MAD peak detection
  segment2.py    experimental spectral-flux onset detector (higher recall, see notes)
  features.py    log-mel / MFCC feature extraction
  detector.py    binary press vs non-press classifier
  ensemble.py    soft-vote SVM + MLP + HistGradientBoosting
  decode.py      char-trigram LM + beam-search shallow fusion
  lexdecode.py   word lexicon + beam search with peak skipping / press insertion
  unsup.py       unsupervised decoding for an unknown keyboard (experimental)
  predict.py     inference on a new .wav
  compare.py     real text vs audio-reconstructed text
  train.py / evaluate.py / prepare.py / cli.py
reports/         classification reports, confusion matrices, experiments.md (local, gitignored)
demo_data/       demo dataset, model and reports, generated by scripts/demo.py (gitignored)
examples/        make_sample.py, which generates sample.wav (the .wav is gitignored)
```

Recordings and trained models (`data/`, `models/`) are gitignored — they are large and
specific to one keyboard/user.

---

## Limitations

- The trained path adapts to a **single keyboard / user**. Accuracy collapses on a different
  keyboard without that keyboard's data. The unsupervised path (above) needs no such data but
  is experimental and far less accurate.
- Needs roughly **~20 samples per key** for good accuracy. Rare keys with 1–3 samples are
  effectively never recognised.
- Current alphabet covers **~30 classes** (a–z + space / backspace / enter / shift). **Digits
  and punctuation are not yet modelled** — text containing them cannot be fully reconstructed.
- Strong background noise degrades accuracy.
- Not robust to very loud mechanical keyboards (baseline features).

## Roadmap

Measured on the holdout with the char-trigram stack (81%), the errors per 100 typed
characters were 9.4 wrong keys, 7.8 missed presses and 1.8 extra keys: the classifier and the
segmenter cost far more than the detector (a perfect detector would have added 3.5 points, a
perfect classifier 8.5). The lexicon decoder recovered most of that from context. Next
levers, in order of expected payoff:

1. **More recordings of the same keyboard**, weighted to the weak keys (k, j, f, v, p, b, d,
   w, g). Per-key accuracy still grows about 4 points per doubling of the training data.
   Public datasets do not help: adding 73k presses from other keyboards, by joint training or
   by pretraining and fine-tuning, left accuracy flat or lower.
2. **Higher-recall segmentation** (`segment2.py`, 98% of presses found). Its extra peaks hurt
   the per-peak decoders; the lexicon decoder can skip peaks, so it may now pay off. Needs the
   classifier and detector retrained on its windows, and the decoder weights re-tuned.
3. **Digit + punctuation coverage** — requires targeted recordings.

### Prior art / references

- CNN on mel-spectrograms — [`k3rnel-pan1c-ksd/automated-keystroke-acoustic-attack`](https://github.com/k3rnel-pan1c-ksd/automated-keystroke-acoustic-attack) (98.1% top-1, within-session).
- Hybrid CoAtNet — [`MomirMilutinovic/keyboard-acoustic-side-channel-attack-coatnet`](https://github.com/MomirMilutinovic/keyboard-acoustic-side-channel-attack-coatnet).
- SpecAugment + per-user adaptation with ~13 samples/key.
