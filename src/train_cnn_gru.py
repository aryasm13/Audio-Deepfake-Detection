# tharun_model.py
# CNN + GRU Model – Runs all 8 optimizer–activation combinations like Arya's file

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import AdamW, RMSprop
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
import io
import sys
import os
import joblib
import config_cnn_gru as config

# Create directories if not exist
os.makedirs(config.BASE_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)

warnings.filterwarnings('ignore')
print("TensorFlow Version:", tf.__version__)

##################################################################
## 1. Load and Preprocess Data
##################################################################
print("\n--- Step 1: Loading and Preprocessing Data ---")

try:
    df = pd.read_csv(config.DATASET_FILE)
    print("✅ Dataset loaded successfully.")
    print("Dataset shape:", df.shape)
except FileNotFoundError:
    print(f"❌ Error: {config.DATASET_FILE} not found.")
    exit()

# Clean and encode
if df.isnull().sum().sum() > 0:
    df.dropna(inplace=True)

X = df.drop('LABEL', axis=1)
y = df['LABEL']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
joblib.dump(encoder, os.path.join(config.BASE_DIR, 'encoder.joblib'))

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, os.path.join(config.BASE_DIR, 'scaler.joblib'))

print(f"Scaler and Encoder saved to: {config.BASE_DIR}")

# Split dataset
X_train, X_temp, y_train, y_temp = train_test_split(
    X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# Reshape for CNN input
X_train_reshaped = np.expand_dims(X_train, axis=2)
X_val_reshaped = np.expand_dims(X_val, axis=2)
X_test_reshaped = np.expand_dims(X_test, axis=2)

print("✅ Data preprocessing complete.")
print(f"Data shape for CNN: {X_train_reshaped.shape}")

##################################################################
## 2. Model Definition
##################################################################
print("\n--- Step 2: Defining CNN+GRU Model ---")

INPUT_SHAPE = (X_train_reshaped.shape[1], X_train_reshaped.shape[2])
LEARNING_RATE = config.LEARNING_RATE
EPOCHS = config.EPOCHS
BATCH_SIZE = config.BATCH_SIZE
PATIENCE = config.PATIENCE

def get_optimizer(optimizer_name):
    if optimizer_name == "AdamW":
        return AdamW(learning_rate=LEARNING_RATE)
    if optimizer_name == "RMSprop":
        return RMSprop(learning_rate=LEARNING_RATE)
    print(f"⚠️ Unknown optimizer '{optimizer_name}', defaulting to AdamW.")
    return AdamW(learning_rate=LEARNING_RATE)

def apply_activation(x, activation_name):
    if activation_name == "leaky_relu":
        return layers.LeakyReLU()(x)
    return layers.Activation(activation_name)(x)

def build_cnn_gru_model(optimizer_name, activation_name, dropout=0.3):
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = layers.Conv1D(64, 3, padding="same")(inputs)
    x = apply_activation(x, activation_name)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 3, padding="same")(x)
    x = apply_activation(x, activation_name)
    x = layers.MaxPooling1D(2)(x)
    x = layers.GRU(128, dropout=dropout, recurrent_dropout=0.2)(x)
    x = layers.Dense(64)(x)
    x = apply_activation(x, activation_name)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=get_optimizer(optimizer_name),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model

print("✅ CNN+GRU model defined.")

##################################################################
## 3. Helper Functions
##################################################################
def capture_model_summary(model):
    stream = io.StringIO()
    sys.stdout = stream
    model.summary()
    sys.stdout = sys.__stdout__
    return stream.getvalue()

def save_history_plots(history, model_name, optimizer_name, activation_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(history.history["accuracy"], label="Train Accuracy")
    ax1.plot(history.history["val_accuracy"], label="Val Accuracy")
    ax1.set_title("Accuracy")
    ax1.legend(); ax1.grid(True)
    ax2.plot(history.history["loss"], label="Train Loss")
    ax2.plot(history.history["val_loss"], label="Val Loss")
    ax2.set_title("Loss")
    ax2.legend(); ax2.grid(True)
    title = f"{model_name} ({optimizer_name}, {activation_name})"
    plt.suptitle(f"Training Curves: {title}", fontsize=16)
    safe = f"{model_name}_{optimizer_name}_{activation_name}".replace(" ", "_")
    filename = os.path.join(config.PLOTS_DIR, f"{safe}_curves.png")
    plt.savefig(filename)
    plt.close()
    return filename

def evaluate_and_save_cm(model, model_name, optimizer_name, activation_name):
    y_pred_proba = model.predict(X_test_reshaped).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1-Score": f1_score(y_test, y_pred)
    }
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f"CM - {model_name} ({optimizer_name}, {activation_name})")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    safe = f"{model_name}_{optimizer_name}_{activation_name}".replace(" ", "_")
    cm_file = os.path.join(config.PLOTS_DIR, f"{safe}_cm.png")
    plt.savefig(cm_file)
    plt.close()
    return metrics, cm_file

def train_and_collect_results(model, model_name, optimizer_name, activation_name):
    exp_name = f"{model_name} ({optimizer_name}, {activation_name})"
    print(f"\n--- Training {exp_name} ---")
    summary = capture_model_summary(model)
    early_stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    history = model.fit(
        X_train_reshaped, y_train,
        validation_data=(X_val_reshaped, y_val),
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        callbacks=[early_stop], verbose=1
    )
    safe = f"{model_name}_{optimizer_name}_{activation_name}".replace(" ", "_")
    model_path = os.path.join(config.MODELS_DIR, f"{safe}_model.keras")
    model.save(model_path)
    plots = save_history_plots(history, model_name, optimizer_name, activation_name)
    metrics, cm_file = evaluate_and_save_cm(model, model_name, optimizer_name, activation_name)
    return {
        "summary": summary,
        "plots": {"curves": plots, "cm": cm_file},
        "metrics": metrics,
        "model_path": model_path,
        "experiment_name": exp_name
    }

##################################################################
## 4. Train and Generate Report
##################################################################
all_report_data = []
model_name = "CNN+GRU"

for optimizer_name in config.OPTIMIZERS_TO_TEST:
    for activation_name in config.ACTIVATIONS_TO_TEST:
        print("\n" + "#"*80)
        print(f"### STARTING EXPERIMENT: {model_name} ({optimizer_name}, {activation_name}) ###")
        print("#"*80)
        tf.keras.backend.clear_session()
        model = build_cnn_gru_model(optimizer_name, activation_name)
        result = train_and_collect_results(model, model_name, optimizer_name, activation_name)
        all_report_data.append(result)

def generate_final_report(all_report_data):
    print("\n\n" + "="*80)
    print(" " * 25 + "DEEPFAKE AUDIO DETECTION REPORT (CNN+GRU)")
    print("="*80)
    for d in all_report_data:
        print(f"\n\n--- Experiment: {d['experiment_name']} ---")
        print("Model Summary:\n", d["summary"])
        print("Saved Model:", d["model_path"])
        print("Training Curves:", d["plots"]["curves"])
        print("Confusion Matrix:", d["plots"]["cm"])
        print("Metrics:")
        for k, v in d["metrics"].items():
            print(f" - {k}: {v:.4f}")
        print("-" * 60)
    summary = pd.DataFrame([{
        "Experiment": d["experiment_name"],
        **d["metrics"]
    } for d in all_report_data]).set_index("Experiment")
    summary = summary.sort_values(by="F1-Score", ascending=False)
    print("\nOverall Summary:")
    print(summary.round(4).to_string())
    print("="*80)

generate_final_report(all_report_data)
