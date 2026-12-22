import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D, MaxPooling1D, Flatten, Dense, Dropout,
    Bidirectional, LSTM, GRU, BatchNormalization, Input
)
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
import io
import sys
import os 
import config_cnn_baselines as config
import joblib

# Create 'models' and 'plots' directories if they don't exist
# We will use the same folders as model.py to keep everything centralized
os.makedirs(config.BASE_DIR, exist_ok=True)
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')
print("TensorFlow Version:", tf.__version__)

##################################################################
## 1. Load and Preprocess the Dataset
##################################################################
print("\n--- Step 1: Loading and Preprocessing Data ---")

try:
    df = pd.read_csv(config.DATASET_FILE) 
    print("Dataset loaded successfully.")
    print("Dataset shape:", df.shape)
except FileNotFoundError:
    print(f"Error: {config.DATASET_FILE} not found.") 
    print("Please make sure the dataset file is in the same directory as this script.")
    exit()

# --- Data Cleaning and Encoding ---
if df.isnull().sum().sum() > 0:
    df.dropna(inplace=True)

X = df.drop('LABEL', axis=1)
y = df['LABEL']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
# Save the encoder (it will overwrite the old one, but that's fine)
joblib.dump(encoder, os.path.join(config.BASE_DIR, 'encoder.joblib'))

# --- Feature Scaling ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
# Save the scaler (it will overwrite the old one, but that's fine)
joblib.dump(scaler, os.path.join(config.BASE_DIR, 'scaler.joblib'))

print(f"Scaler and Encoder saved to: {config.BASE_DIR}")

# --- Data Splitting (70/15/15 split like model.py) ---
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# --- Reshaping Data for 1D CNN Models ---
# This is the key change: (samples, features, 1)
X_train_reshaped = np.expand_dims(X_train, axis=2)
X_val_reshaped = np.expand_dims(X_val, axis=2)
X_test_reshaped = np.expand_dims(X_test, axis=2)

print("Data preprocessing complete.")
print(f"Data shape for CNNs: {X_train_reshaped.shape}")

##################################################################
## 2. Model Implementation (CNN, CNN+BiLSTM, CNN+GRU)
##################################################################
print("\n--- Step 2: Defining Models ---")

# --- Model Hyperparameters ---
# (features, channels) -> (26, 1)
INPUT_SHAPE = (X_train_reshaped.shape[1], X_train_reshaped.shape[2]) 
LEARNING_RATE = config.LEARNING_RATE
EPOCHS = config.EPOCHS
BATCH_SIZE = config.BATCH_SIZE
# We'll hardcode patience=10 based on your example
PATIENCE = 10 

# --- Model 1: CNN ---
def build_cnn_model():
    model = Sequential([
        Input(shape=INPUT_SHAPE),
        Conv1D(32, 3, activation='relu'),
        MaxPooling1D(2),
        Conv1D(64, 3, activation='relu'),
        MaxPooling1D(2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid') # Binary output
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy', # Binary loss
                  metrics=['accuracy'])
    return model

# --- Model 2: CNN + BiLSTM ---
def build_cnn_bilstm_model():
    model = Sequential([
        Input(shape=INPUT_SHAPE),
        Conv1D(64, 3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        Conv1D(128, 3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(2),
        # Remove Flatten() to pass sequence to LSTM
        Bidirectional(LSTM(128, return_sequences=False, dropout=0.3, recurrent_dropout=0.2)),
        Dense(128, activation='relu'),
        Dropout(0.3),
        Dense(1, activation='sigmoid') # Binary output
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy', # Binary loss
                  metrics=['accuracy'])
    return model

# --- Model 3: CNN + GRU ---
def build_cnn_gru_model():
    model = Sequential([
        Input(shape=INPUT_SHAPE),
        Conv1D(64, 3, activation='relu'),
        MaxPooling1D(2),
        Conv1D(128, 3, activation='relu'),
        MaxPooling1D(2),
        # Remove Flatten() to pass sequence to GRU
        GRU(64, dropout=0.3, recurrent_dropout=0.2),
        Dense(64, activation='relu'),
        Dropout(0.4),
        Dense(1, activation='sigmoid') # Binary output
    ])
    model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
                  loss='binary_crossentropy', # Binary loss
                  metrics=['accuracy'])
    return model

print("All models defined.")

##################################################################
## 3. Helper Functions (Same as model.py)
##################################################################

def capture_model_summary(model):
    """Captures the model summary as a string."""
    stream = io.StringIO()
    sys.stdout = stream
    model.summary()
    sys.stdout = sys.__stdout__
    summary_string = stream.getvalue()
    return summary_string

def save_history_plots(history, model_name):
    """Saves training & validation accuracy and loss plots to the 'plots' folder."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    ax1.plot(history.history['accuracy'], label='Train Accuracy')
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
    ax1.set_title(f'{model_name} - Accuracy')
    ax1.legend(); ax1.grid(True)
    ax2.plot(history.history['loss'], label='Train Loss')
    ax2.plot(history.history['val_loss'], label='Validation Loss')
    ax2.set_title(f'{model_name} - Loss')
    ax2.legend(); ax2.grid(True)
    plt.suptitle(f'Training and Validation Curves for {model_name}', fontsize=16)
    
    safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
    filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_curves.png")
    plt.savefig(filename)
    plt.close() 
    return filename

def evaluate_and_save_cm(model, model_name):
    """Evaluates the model and saves the confusion matrix plot to the 'plots' folder."""
    # Use X_test_reshaped for this script's models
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
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f'Confusion Matrix - {model_name}')
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
    cm_filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_confusion_matrix.png")
    
    plt.savefig(cm_filename)
    plt.close()
    
    return metrics, cm_filename

def train_and_collect_results(model, model_name):
    """Trains a model, saves it, and collects all relevant results."""
    print(f"\n--- Training {model_name} ---")
    model_summary = capture_model_summary(model)
    early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    
    history = model.fit(
        X_train_reshaped, y_train, # Use CNN-ready data
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=(X_val_reshaped, y_val), # Use CNN-ready data
        callbacks=[early_stopping], verbose=1
    )
    
    print(f"\n--- Saving {model_name} ---")
    safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
    model_filename = os.path.join(config.MODELS_DIR, f"{safe_name}_model.keras")
    model.save(model_filename)
    print(f"Model saved to: {model_filename}")
    
    print(f"--- Evaluating {model_name} ---")
    plot_filename = save_history_plots(history, model_name)
    metrics, cm_filename = evaluate_and_save_cm(model, model_name)
    
    return {
        "summary": model_summary,
        "plots": {"curves": plot_filename, "confusion_matrix": cm_filename},
        "metrics": metrics,
        "model_path": model_filename  
    }

##################################################################
## 4. Execution and Report Generation
##################################################################

report_data = {}

models_to_run = {
    "CNN": build_cnn_model(),
    "CNN+BiLSTM": build_cnn_bilstm_model(),
    "CNN+GRU": build_cnn_gru_model()
}

for name, model in models_to_run.items():
    report_data[name] = train_and_collect_results(model, name)

def generate_final_report(report_data):
    """Prints the final formatted report to the console."""
    print("\n\n" + "="*80)
    print(" " * 25 + "DEEPFAKE AUDIO DETECTION REPORT (CNN Models)")
    print("="*80)

    for name, data in report_data.items():
        print(f"\n\n--- Model: {name} ---\n")
        print("#### Model Summary ####")
        print(data['summary'])
        
        print("\n#### Model Saving ####")
        print(f"Trained model saved to: {data['model_path']}")
        
        print("\n#### Training & Validation ####")
        print(f"Training & Validation Curves saved to: {data['plots']['curves']}")
        
        print("\n#### Testing & Evaluation ####")
        print("Evaluation Metrics on Test Data:")
        for metric, value in data['metrics'].items():
            print(f"- {metric}: {value:.4f}")
        print(f"\nConfusion Matrix saved to: {data['plots']['confusion_matrix']}")
        print("-" * 50)

    print("\n\n" + "="*80)
    print(" " * 24 + "COMPARATIVE PERFORMANCE SUMMARY")
    print("="*80 + "\n")

    summary_metrics = {name: data['metrics'] for name, data in report_data.items()}
    results_df = pd.DataFrame(summary_metrics).T.round(4)
    
    print(results_df.to_string())
    print("\n" + "="*80)

# --- Generate the Final Report ---
generate_final_report(report_data)