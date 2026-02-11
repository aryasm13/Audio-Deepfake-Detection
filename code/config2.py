# config2.py
# Updated project settings and hyperparameters for Drashya's workspace.

import os

# --- Base Project Path --- (Edit this if you want a different location)
BASE_DIR = "/content/drive/MyDrive/AI_PROJECT_DEPLOY/code"

# --- Project Folder Paths ---
PLOTS_DIR = os.path.join(BASE_DIR, "plots/drashya")
MODELS_DIR = os.path.join(BASE_DIR, "models/drashya")

# --- Dataset Path ---
DATASET_FILE = os.path.join(BASE_DIR, "DATASET-balanced.csv")

# --- Model Hyperparameters ---
LEARNING_RATE = 0.0008
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 10  # Early stopping patience

# --- EXPERIMENT CONTROLS ---
OPTIMIZERS_TO_TEST = ["AdamW", "RMSprop"]
ACTIVATIONS_TO_TEST = ["relu", "leaky_relu", "swish", "tanh"]
