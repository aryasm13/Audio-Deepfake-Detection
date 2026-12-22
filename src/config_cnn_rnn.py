# config_cnn_rnn.py
# Settings and hyperparameters for the CNN + RNN experiments.
# Hyperparameters are exactly as they were for the recorded run. Only the paths
# changed: they are now resolved from the repository root, so the scripts run
# from a fresh clone instead of one fixed Google Drive folder.

import os

# Repository root, resolved from this file (src/ -> repo root).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Where the fitted StandardScaler and LabelEncoder are written.
BASE_DIR = os.path.join(REPO_ROOT, "models")

# Output folders for this architecture.
PLOTS_DIR = os.path.join(REPO_ROOT, "results", "cnn_rnn")
MODELS_DIR = os.path.join(REPO_ROOT, "models", "sweep", "cnn_rnn")

# Dataset.
DATASET_FILE = os.path.join(REPO_ROOT, "data", "DATASET-balanced.csv")

# Model hyperparameters
LEARNING_RATE = 0.0008
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 10  # early stopping patience

# Experiment grid: 2 optimizers x 4 activations = 8 runs
OPTIMIZERS_TO_TEST = ["AdamW", "RMSprop"]
ACTIVATIONS_TO_TEST = ["relu", "leaky_relu", "swish", "tanh"]
