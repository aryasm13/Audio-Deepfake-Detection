# Deepfake Audio Detection using Hybrid Deep Learning Models

Three hybrid classifiers that separate real speech from synthetic (deepfake) speech
using 26 handcrafted acoustic features. Trained and compared across 2 optimizers and
4 activation functions on the DEEP-VOICE dataset, with the training logs kept in the
repository.

## Problem

Voice conversion and text-to-speech systems can now clone a voice closely enough to
fool a listener, which puts voice authentication, journalism and legal evidence at
risk. The task here is binary: given a piece of speech audio, decide whether it is
genuine or machine-generated.

## Approach

### Features

Every sample is reduced to 26 numbers, computed with librosa at a 22,050 Hz sample
rate:

| Group | Features |
|---|---|
| Spectral | `chroma_stft`, `spectral_centroid`, `spectral_bandwidth`, `rolloff` |
| Energy and waveform | `rms`, `zero_crossing_rate` |
| Cepstral | `mfcc1` to `mfcc20` |

In the training table, these are computed over **one-second windows** of audio. At
inference time `src/extract_features.py` and the predict scripts mean-pool each
feature over the **whole file** instead. See Limitations.

### Pipeline

```mermaid
flowchart TD
    subgraph T[Training]
        C[data/DATASET-balanced.csv<br/>68,889 rows x 26 features] --> D[LabelEncoder on LABEL]
        D --> E[StandardScaler]
        E --> F[Random 70/15/15 split<br/>random_state=42, stratified]
        F --> G1[RNN + Transformer]
        F --> G2[CNN + RNN]
        F --> G3[CNN + GRU]
    end
    subgraph I[Inference]
        A[Audio file] --> B[librosa: 26 features<br/>mean-pooled over the file]
        B --> S[saved StandardScaler]
        S --> M[saved model]
        M --> O[sigmoid: REAL or FAKE]
    end
    G1 -.saved to models/.-> M
```

### Architectures

Each takes the 26 features as a short sequence and ends in a single sigmoid unit
trained with binary cross-entropy.

**RNN + Transformer** (`src/train_rnn_transformer.py`), input shape `(1, 26)`,
608,901 parameters:

1. `LSTM(128, return_sequences=True)`
2. `Dropout(0.25)`
3. Transformer encoder block: `MultiHeadAttention(num_heads=4, key_dim=256, dropout=0.25)`, `Dropout`, `LayerNormalization` over a residual, then `Conv1D(filters=4, kernel_size=1)`, activation, `Dropout`, `Conv1D(filters=128, kernel_size=1)`, `LayerNormalization` over a residual
4. `GlobalAveragePooling1D(data_format="channels_first")`
5. `Dense(128)`, activation, `Dropout(0.25)`
6. `Dense(1, activation="sigmoid")`

Note on step 4: because the sequence is one step long and `channels_first` treats that
single step as the channel axis, this layer averages the 128 transformer outputs into
**one scalar**. The recorded layer table shows its output shape as `(None, 1)` and the
following `Dense(128)` holding only 256 parameters. So roughly 527,000 attention
parameters feed a one-number bottleneck. The rest of the network sits behind it.

**CNN + RNN** (`src/train_cnn_rnn.py`), input shape `(26, 1)`, 321,921 parameters.
The recurrent layer is a bidirectional LSTM, despite the "RNN" in the name:

1. `Conv1D(64, 3, padding="same")`, activation, `BatchNormalization`, `MaxPooling1D(2)`, `Dropout(0.25)`
2. `Conv1D(128, 3, padding="same")`, activation, `BatchNormalization`, `MaxPooling1D(2)`, `Dropout(0.25)`
3. `Bidirectional(LSTM(128))`, `Dropout(0.25)`
4. `Dense(128)`, activation, `Dropout(0.25)`
5. `Dense(1, activation="sigmoid")`

**CNN + GRU** (`src/train_cnn_gru.py`), input shape `(26, 1)`:

1. `Conv1D(64, 3, padding="same")`, activation, `MaxPooling1D(2)`
2. `Conv1D(128, 3, padding="same")`, activation, `MaxPooling1D(2)`
3. `GRU(128, dropout=0.3, recurrent_dropout=0.2)`
4. `Dense(64)`, activation, `Dropout(0.3)`
5. `Dense(1, activation="sigmoid")`

`src/train_cnn_baselines.py` holds an earlier round of single architectures (CNN,
CNN + BiLSTM, CNN + GRU) kept for reference.

### Training setup

| Setting | Value |
|---|---|
| Optimizers compared | AdamW, RMSprop |
| Activations compared | relu, leaky_relu, swish, tanh |
| Runs per architecture | 8 (every optimizer and activation pair) |
| Learning rate | 0.0008 |
| Epochs | 50 |
| Batch size | 32 |
| Loss | binary cross-entropy |
| Early stopping | `val_loss`, patience 10, `restore_best_weights=True` |
| Split | 70% train, 15% validation, 15% test, stratified, `random_state=42` |
| Framework | TensorFlow 2.19.0 on a Colab GPU |

The `L2_REG_STRENGTH` value in the configs is left over from an earlier version and
is not read by any model.

## Dataset

| | |
|---|---|
| Name | DEEP-VOICE: DeepFake Voice Recognition, by Jordan J. Bird |
| Source | https://www.kaggle.com/datasets/birdy654/deep-voice-deepfake-voice-recognition |
| Paper | Bird and Lotfi, arXiv:2308.12734 |
| License | MIT, which is why the feature table is committed here |
| Rows in this copy | 68,889, each one second of audio |
| Columns | 26 features plus `LABEL` |

| Label | Rows | Share |
|---|---|---|
| REAL | 36,056 | 52.3% |
| FAKE | 32,833 | 47.7% |

The source audio is real speech from eight public figures plus fakes made by
converting those voices to one another with Retrieval-based Voice Conversion. The
copy here is larger than the published CSV because the project added self-recorded
audio; the repository does not record which rows those are. Download instructions and
the full licence note are in [data/README.md](data/README.md).

## Results

All numbers are on the 15% test split (about 10,333 rows) of a random, window-level
split. Best configuration per architecture:

| Architecture | Optimizer | Activation | Accuracy | Precision | Recall | F1 | Source |
|---|---|---|---|---|---|---|---|
| RNN + Transformer | AdamW | tanh | 99.91% | 0.9989 | 0.9994 | 0.9992 | notebook output |
| RNN + Transformer | AdamW | leaky_relu | 99.91% | 0.9993 | 0.9991 | 0.9992 | notebook output |
| CNN + RNN | RMSprop | swish | 99.89% | 0.9994 | 0.9985 | 0.9990 | notebook output |
| CNN + GRU | RMSprop | relu | 99.84% | 0.9985 | 0.9983 | 0.9984 | report only |

Across all 24 configurations accuracy sits between 99.69% and 99.91%. The per-run
tables for RNN + Transformer and CNN + RNN are reproducible from the saved output of
[notebooks/deepfake_audio_detection.ipynb](notebooks/deepfake_audio_detection.ipynb).
The CNN + GRU cell in that notebook has no saved output, so those figures are quoted
from the report in [paper/](paper/) and are not reproducible from this repository.
Training curves and confusion matrices for every run are in [results/](results/).

**Results use a random sample-level split; speaker-level evaluation is future work.**

## Limitations

The headline accuracy is real in the sense that the code produces it, but it should
not be read as 99.91% at detecting deepfakes in the wild. The reasons are below.

**The split does not separate recordings or speakers.** A row is one second of audio.
Whole recordings were cut into thousands of one-second rows, then split at random, so
adjacent seconds of the same sentence, by the same speaker, converted by the same RVC
model, end up in both the training and the test set. The model can score highly by
recognising recordings it has already seen. The committed CSV has no speaker, file or
window index column, so a speaker-level or recording-level split cannot be built from
it; that needs re-extraction from the source audio.

**The scaler saw the test data.** `StandardScaler` is fit on all 68,889 rows before
the split. The shipped `models/scaler.joblib` records `n_samples_seen_ = 68889`, which
confirms it.

**There is no generalisation gap, which is itself the warning sign.** In the best run,
training accuracy finished at 0.9994 and validation at 0.9981, tracking each other for
all 50 epochs. Early stopping never triggered in any of the 16 runs with saved logs.
Independent validation data would normally diverge from training well before this.

**The dataset has 451 exactly duplicated rows**, which a random split can place on both
sides of the train and test boundary.

**The best architecture has a one-number bottleneck.** As described above, the pooling
layer in the RNN + Transformer collapses the 128-dimensional attention output to a single
scalar before the classifier. That the model still reaches 99.91% says more about how
separable this feature table is than about the attention stack, most of whose capacity
cannot reach the output.

**Training and inference do not see the same kind of input.** Training rows summarise
one second of audio. The predict scripts mean-pool each feature over an entire file,
so a 30-second clip becomes one heavily averaged vector, which has a much narrower
spread than any row the scaler and model were fit on.

**The one real-world test in the notebook failed.** The saved prediction cell uploads
`file1.mp3` and runs all 8 RNN + Transformer variants. Every one returns FAKE with a
confidence of 0.0000, where 0 is FAKE and 1 is REAL. Eight independently trained models
agreeing at a fully saturated probability is characteristic of input that falls outside
the range they were fit on, and is consistent with the mismatch described above.

**There is no ensemble.** The report describes an ensemble of the three best models.
`src/predict.py` loads all three and prints their predictions side by side; nothing
combines them into a single decision.

**The report and the code disagree about the split.** The report states 80/10/10; the
code does 70/15/15. The reported metrics come from the code, so 70/15/15 is what the
numbers reflect.

Worth doing next: a speaker-held-out split re-extracted from the source audio, a scaler
fit on the training split only, per-window inference instead of whole-file pooling, and
evaluation against generators the models never saw.

## How to run

```bash
git clone https://github.com/aryasm13/Audio-Deepfake-Detection.git
cd Audio-Deepfake-Detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Train one architecture over all 8 optimizer and activation pairs. Each script reads
`data/DATASET-balanced.csv`, writes weights to `models/sweep/<name>/` and figures to
`results/<name>/`, then prints a comparison table:

```bash
python src/train_rnn_transformer.py
python src/train_cnn_rnn.py
python src/train_cnn_gru.py
```

Expect a few hours per script on a GPU. The recorded runs took about 153 minutes for
RNN + Transformer and 200 minutes for CNN + RNN.

Classify a single audio file with the three best saved models:

```bash
python src/predict.py path/to/audio.wav audio.wav
```

The first argument is the file to read, the second is the name shown in the output. The
script writes a mel-spectrogram to `results/predictions/` and deletes the first path
when it finishes, so pass a copy.

Append your own audio to the feature table, which **overwrites
`data/DATASET-balanced.csv` in place**:

```bash
python src/extract_features.py
```

Paths in every script resolve from the repository root, so the scripts work from a
clean clone without editing anything.

## Repository structure

```
.
├── data/
│   ├── DATASET-balanced.csv      feature table, 68,889 rows
│   └── README.md                 source, licence, download steps
├── models/
│   ├── best/                     the three best models, one per architecture
│   ├── encoder.joblib            LabelEncoder: 0 = FAKE, 1 = REAL
│   └── scaler.joblib             StandardScaler fit during training
├── notebooks/
│   └── deepfake_audio_detection.ipynb   Colab run record with saved training logs
├── paper/
│   ├── AI_Project_Final_Report.pdf
│   ├── AI_Project_Final_Report_EDITABLE.docx
│   └── flowchart_final.docx
├── results/
│   ├── baselines/                figures from the earlier single-architecture round
│   ├── cnn_gru/                  8 runs: curves and confusion matrices
│   ├── cnn_rnn/                  8 runs
│   └── rnn_transformer/          8 runs
├── src/
│   ├── config_*.py               paths and hyperparameters, one per architecture
│   ├── train_*.py                training and evaluation sweeps
│   ├── predict*.py               inference on a single audio file
│   └── extract_features.py       add new audio to the feature table
├── requirements.txt
└── README.md
```

The full 24-run weight sweep is about 117 MB and is not committed; `models/sweep/` is
listed in `.gitignore`. Re-running the training scripts recreates it. The notebook is
kept as the record of the original Colab run, so its cells still refer to the file
names used before this restructure.

## Context

Course project for BITE308L Artificial Intelligence, School of Computer Science and
Information Systems, Vellore Institute of Technology, 2024-25.

## Paper

The full report, including the literature survey and the complete 24-run results table,
is at [paper/AI_Project_Final_Report.pdf](paper/AI_Project_Final_Report.pdf). An
editable copy and the pipeline flowchart are in the same folder.

## License

No licence is set, so default copyright applies and reuse needs permission. The dataset
is separately under the MIT licence held by its author; see [data/README.md](data/README.md).
