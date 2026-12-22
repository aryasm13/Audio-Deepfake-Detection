# Data

## What is in this folder

`DATASET-balanced.csv` is committed here (31.7 MB, 68,889 rows, 27 columns). It
is the only input the training scripts read. No audio is needed to train or to
reproduce the reported numbers.

## Source

| | |
|---|---|
| Dataset | DEEP-VOICE: DeepFake Voice Recognition |
| Author | Jordan J. Bird |
| Kaggle | https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition |
| Paper | J. J. Bird and A. Lotfi, "Real-time Detection of AI-Generated Speech for DeepFake Voice Conversion", arXiv:2308.12734, 2023. https://arxiv.org/abs/2308.12734 |
| License | MIT. The Kaggle licence field reads "Other (specified in description)" and the description sets out the MIT terms in full. Redistribution is allowed as long as the copyright and permission notice are kept, which is why the CSV can live in this repository. |

The original data is real speech from eight public figures, plus fake versions
produced by converting each of those voices to the others with Retrieval-based
Voice Conversion (RVC). Background audio is separated out before conversion and
layered back on afterwards.

## What one row is

**One row is one second of audio, not one clip and not one speaker.** The Kaggle
description states that the features are extracted from one-second windows. Each
row holds 26 numbers summarising that window:

- `chroma_stft`, `rms`, `spectral_centroid`, `spectral_bandwidth`, `rolloff`, `zero_crossing_rate`
- `mfcc1` to `mfcc20`
- `LABEL`, which is `REAL` or `FAKE`

This matters for how the results should be read. See the Results section of the
top-level README.

## Class balance in this copy

| Label | Rows | Share |
|---|---|---|
| REAL | 36,056 | 52.3% |
| FAKE | 32,833 | 47.7% |
| Total | 68,889 | |

Despite the file name, this copy is not exactly balanced. It is also larger than
the published DEEP-VOICE CSV. The project report states that extra self-recorded
audio was added to the original Kaggle data. The repository holds no record of
which rows those are, so the extra rows cannot be separated from the Kaggle rows
or attributed to a source.

## Getting the data again

The copy in this folder is enough to run everything. To fetch the original from
Kaggle instead:

```bash
pip install kaggle
# Put your Kaggle API token at ~/.kaggle/kaggle.json first.
kaggle datasets download -d birdy654/deep-voice-deepfake-voice-recognition
unzip deep-voice-deepfake-voice-recognition.zip -d data/raw
```

The archive is about 5.3 GB because it includes the raw audio. The feature table
is at `KAGGLE/DATASET-balanced.csv` inside it. Note that the published CSV has
fewer rows than the copy committed here, so numbers reproduced from it will not
match the reported results exactly.

`data/raw/` is listed in `.gitignore`.

## A warning about extract_features.py

`src/extract_features.py` appends newly extracted rows to
`data/DATASET-balanced.csv` and overwrites it in place. Copy the file first if
you want to keep the version the published results were produced from.
