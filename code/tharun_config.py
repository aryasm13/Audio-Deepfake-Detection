# config.py
# This file holds all your project settings and hyperparameters.

import os

# --- Base Project Path ---
# This is the folder where your script and dataset are.
BASE_DIR = "/content/drive/My Drive/AI_PROJECT_DEPLOY/code/"

# --- Project Folder Paths ---
# This will save to: /content/drive/My Drive/AI_PROJECT_DEPLOY/code/plots/
PLOTS_DIR = os.path.join(BASE_DIR, "plots/tharun")
# This will save to: /content/drive/My Drive/AI_PROJECT_DEPLOY/code/models/
MODELS_DIR = os.path.join(BASE_DIR, "models/tharun")

# --- Dataset Path ---
DATASET_FILE = os.path.join(BASE_DIR, "DATASET-balanced.csv")


# --- Model Hyperparameters ---
LEARNING_RATE = 0.0008
EPOCHS = 50
BATCH_SIZE = 32
PATIENCE = 10 # Early stopping patience
L2_REG_STRENGTH = 0.001 
# --- EXPERIMENT CONTROLS ---

# Define all optimizers you want to test
# As requested: "AdamW" and "RMSprop"
OPTIMIZERS_TO_TEST = ["AdamW", "RMSprop"]

# Define all hidden activation functions you want to test
# As requested: "relu", "leaky_relu", "swish", and "tanh"
ACTIVATIONS_TO_TEST = ["relu", "leaky_relu", "swish", "tanh"]