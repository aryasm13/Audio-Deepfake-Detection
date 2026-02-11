# # Import necessary libraries
# import pandas as pd
# import numpy as np
# import tensorflow as tf
# from tensorflow import keras
# from tensorflow.keras.models import Sequential
# from tensorflow.keras.layers import (
#     Conv1D, MaxPooling1D, Flatten, Dense, Dropout,
#     Bidirectional, LSTM, GRU, BatchNormalization, Input,
#     SimpleRNN  # <-- Added SimpleRNN for your CNN+RNN model
# )
# from tensorflow.keras.optimizers import Adam
# import matplotlib.pyplot as plt
# import seaborn as sns
# from sklearn.model_selection import train_test_split
# from sklearn.preprocessing import StandardScaler, LabelEncoder
# from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
# import warnings
# import io
# import sys
# import os 
# import config  # Using the original config.py
# import joblib

# # Create 'models' and 'plots' directories if they don't exist
# os.makedirs(config.MODELS_DIR, exist_ok=True)
# os.makedirs(config.PLOTS_DIR, exist_ok=True)

# # Suppress warnings for cleaner output
# warnings.filterwarnings('ignore')
# print("TensorFlow Version:", tf.__version__)

# ##################################################################
# ## 1. Load and Preprocess the Dataset
# ##################################################################
# print("\n--- Step 1: Loading and Preprocessing Data ---")

# try:
#     df = pd.read_csv(config.DATASET_FILE) 
#     print("Dataset loaded successfully.")
#     print("Dataset shape:", df.shape)
# except FileNotFoundError:
#     print(f"Error: {config.DATASET_FILE} not found.") 
#     print("Please make sure the dataset file is in the same directory as this script.")
#     exit()

# # --- Data Cleaning and Encoding ---
# if df.isnull().sum().sum() > 0:
#     df.dropna(inplace=True)

# X = df.drop('LABEL', axis=1)
# y = df['LABEL']

# encoder = LabelEncoder()
# y_encoded = encoder.fit_transform(y)
# joblib.dump(encoder, 'encoder.joblib')

# # --- Feature Scaling ---
# scaler = StandardScaler()
# X_scaled = scaler.fit_transform(X)
# joblib.dump(scaler, 'scaler.joblib')

# print("Scaler and Encoder saved to encoder.joblib and scaler.joblib")

# # --- Data Splitting (70/15/15 split like model.py) ---
# X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)
# X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# # --- Reshaping Data for 1D CNN / Recurrent Models ---
# # Shape: (samples, features, 1) -> (None, 26, 1)
# # This treats the 26 features as a sequence of 26 steps
# X_train_reshaped = np.expand_dims(X_train, axis=2)
# X_val_reshaped = np.expand_dims(X_val, axis=2)
# X_test_reshaped = np.expand_dims(X_test, axis=2)

# print("Data preprocessing complete.")
# print(f"Data shape for Recurrent/CNN models: {X_train_reshaped.shape}")

# ##################################################################
# ## 2. Model Implementation (BiLSTM, GRU, CNN+RNN)
# ##################################################################
# print("\n--- Step 2: Defining Models ---")

# # --- Model Hyperparameters ---
# INPUT_SHAPE = (X_train_reshaped.shape[1], X_train_reshaped.shape[2]) # (26, 1)
# LEARNING_RATE = config.LEARNING_RATE
# EPOCHS = config.EPOCHS
# BATCH_SIZE = config.BATCH_SIZE
# PATIENCE = 10 # Hardcoded as per your model3.py example

# # --- Model 1: BiLSTM (Pure) ---
# def build_bilstm_model():
#     model = Sequential([
#         Input(shape=INPUT_SHAPE),
#         # Two stacked BiLSTM layers
#         Bidirectional(LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)),
#         Bidirectional(LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.2)),
#         Flatten(),
#         Dense(64, activation='relu'),
#         Dropout(0.5),
#         Dense(1, activation='sigmoid') # Binary output
#     ])
#     model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
#                   loss='binary_crossentropy', # Binary loss
#                   metrics=['accuracy'])
#     return model

# # --- Model 2: GRU (Pure) ---
# def build_gru_model():
#     model = Sequential([
#         Input(shape=INPUT_SHAPE),
#         # Two stacked GRU layers
#         GRU(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
#         GRU(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.2),
#         Flatten(),
#         Dense(64, activation='relu'),
#         Dropout(0.5),
#         Dense(1, activation='sigmoid') # Binary output
#     ])
#     model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
#                   loss='binary_crossentropy', # Binary loss
#                   metrics=['accuracy'])
#     return model

# # --- Model 3: CNN + RNN (SimpleRNN) ---
# def build_cnn_rnn_model():
#     model = Sequential([
#         Input(shape=INPUT_SHAPE),
#         Conv1D(64, 3, activation='relu'),
#         MaxPooling1D(2),
#         Conv1D(128, 3, activation='relu'),
#         MaxPooling1D(2),
#         # Pass the sequence of convolved features to the RNN
#         SimpleRNN(64, dropout=0.3, recurrent_dropout=0.2),
#         Dense(64, activation='relu'),
#         Dropout(0.4),
#         Dense(1, activation='sigmoid') # Binary output
#     ])
#     model.compile(optimizer=Adam(learning_rate=LEARNING_RATE),
#                   loss='binary_crossentropy', # Binary loss
#                   metrics=['accuracy'])
#     return model

# print("All models defined.")

# ##################################################################
# ## 3. Helper Functions (Same as model.py/model3.py)
# ##################################################################

# def capture_model_summary(model):
#     """Captures the model summary as a string."""
#     stream = io.StringIO()
#     sys.stdout = stream
#     model.summary()
#     sys.stdout = sys.__stdout__
#     summary_string = stream.getvalue()
#     return summary_string

# def save_history_plots(history, model_name):
#     """Saves training & validation accuracy and loss plots to the 'plots' folder."""
#     fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
#     ax1.plot(history.history['accuracy'], label='Train Accuracy')
#     ax1.plot(history.history['val_accuracy'], label='Validation Accuracy')
#     ax1.set_title(f'{model_name} - Accuracy')
#     ax1.legend(); ax1.grid(True)
#     ax2.plot(history.history['loss'], label='Train Loss')
#     ax2.plot(history.history['val_loss'], label='Validation Loss')
#     ax2.set_title(f'{model_name} - Loss')
#     ax2.legend(); ax2.grid(True)
#     plt.suptitle(f'Training and Validation Curves for {model_name}', fontsize=16)
    
#     safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
#     filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_curves.png")
#     plt.savefig(filename)
#     plt.close() 
#     return filename

# def evaluate_and_save_cm(model, model_name):
#     """Evaluates the model and saves the confusion matrix plot to the 'plots' folder."""
#     y_pred_proba = model.predict(X_test_reshaped).flatten()
#     y_pred = (y_pred_proba > 0.5).astype(int)
    
#     metrics = {
#         "Accuracy": accuracy_score(y_test, y_pred),
#         "Precision": precision_score(y_test, y_pred),
#         "Recall": recall_score(y_test, y_pred),
#         "F1-Score": f1_score(y_test, y_pred)
#     }
    
#     cm = confusion_matrix(y_test, y_pred)
#     plt.figure(figsize=(6, 5))
#     sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
#                 xticklabels=encoder.classes_, yticklabels=encoder.classes_)
#     plt.title(f'Confusion Matrix - {model_name}')
#     plt.xlabel('Predicted Label')
#     plt.ylabel('True Label')
    
#     safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
#     cm_filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_confusion_matrix.png")
    
#     plt.savefig(cm_filename)
#     plt.close()
    
#     return metrics, cm_filename

# def train_and_collect_results(model, model_name):
#     """Trains a model, saves it, and collects all relevant results."""
#     print(f"\n--- Training {model_name} ---")
#     model_summary = capture_model_summary(model)
#     early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    
#     history = model.fit(
#         X_train_reshaped, y_train,
#         epochs=EPOCHS, batch_size=BATCH_SIZE,
#         validation_data=(X_val_reshaped, y_val),
#         callbacks=[early_stopping], verbose=1
#     )
    
#     print(f"\n--- Saving {model_name} ---")
#     safe_name = model_name.replace(" ", "_").replace("+", "_").replace("(", "").replace(")", "")
#     model_filename = os.path.join(config.MODELS_DIR, f"{safe_name}_model.keras")
#     model.save(model_filename)
#     print(f"Model saved to: {model_filename}")
    
#     print(f"--- Evaluating {model_name} ---")
#     plot_filename = save_history_plots(history, model_name)
#     metrics, cm_filename = evaluate_and_save_cm(model, model_name)
    
#     return {
#         "summary": model_summary,
#         "plots": {"curves": plot_filename, "confusion_matrix": cm_filename},
#         "metrics": metrics,
#         "model_path": model_filename  
#     }

# ##################################################################
# ## 4. Execution and Report Generation
# ##################################################################

# report_data = {}

# models_to_run = {
#     "BiLSTM": build_bilstm_model(),
#     "GRU": build_gru_model(),
#     "CNN+RNN": build_cnn_rnn_model()
# }

# for name, model in models_to_run.items():
#     report_data[name] = train_and_collect_results(model, name)

# def generate_final_report(report_data):
#     """Prints the final formatted report to the console."""
#     print("\n\n" + "="*80)
#     print(" " * 25 + "DEEPFAKE AUDIO DETECTION REPORT (Recurrent Models)")
#     print("="*80)

#     for name, data in report_data.items():
#         print(f"\n\n--- Model: {name} ---\n")
#         print("#### Model Summary ####")
#         print(data['summary'])
        
#         print("\n#### Model Saving ####")
#         print(f"Trained model saved to: {data['model_path']}")
        
#         print("\n#### Training & Validation ####")
#         print(f"Training & Validation Curves saved to: {data['plots']['curves']}")
        
#         print("\n#### Testing & Evaluation ####")
#         print("Evaluation Metrics on Test Data:")
#         for metric, value in data['metrics'].items():
#             print(f"- {metric}: {value:.4f}")
#         print(f"\nConfusion Matrix saved to: {data['plots']['confusion_matrix']}")
#         print("-" * 50)

#     print("\n\n" + "="*80)
#     print(" " * 24 + "COMPARATIVE PERFORMANCE SUMMARY")
#     print("="*80 + "\n")

#     summary_metrics = {name: data['metrics'] for name, data in report_data.items()}
#     results_df = pd.DataFrame(summary_metrics).T.round(4)
    
#     print(results_df.to_string())
#     print("\n" + "="*80)

# # --- Generate the Final Report ---
# generate_final_report(report_data)
# drashya_model.py
# CNN + RNN (Conv1D -> BiLSTM) training script that runs 8 experiments (2 optimizers x 4 activations).
# Saves models, plots, and a final report.

import os
import io
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import RMSprop
# AdamW will be referred to via tf.keras.optimizers.AdamW

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import config2 as config  # using the updated config2.py

# Create required directories
os.makedirs(config.MODELS_DIR, exist_ok=True)
os.makedirs(config.PLOTS_DIR, exist_ok=True)
os.makedirs(config.BASE_DIR, exist_ok=True)

# Suppress warnings
warnings.filterwarnings("ignore")
print("TensorFlow Version:", tf.__version__)

########################################################################
# 1) Load and preprocess
########################################################################
print("\n--- Loading dataset ---")
try:
    df = pd.read_csv(config.DATASET_FILE)
    print("Loaded:", config.DATASET_FILE)
    print("Shape:", df.shape)
except FileNotFoundError:
    raise FileNotFoundError(f"Dataset not found at {config.DATASET_FILE}. Please put dataset there or update config2.py")

# Drop NA rows if any
if df.isnull().sum().sum() > 0:
    df = df.dropna().reset_index(drop=True)
    print("Dropped NA rows; new shape:", df.shape)

if 'LABEL' not in df.columns:
    raise ValueError("Expected a 'LABEL' column in the CSV.")

X = df.drop(columns=['LABEL'])
y = df['LABEL']

# Encode labels
encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
joblib.dump(encoder, os.path.join(config.BASE_DIR, "encoder.joblib"))

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, os.path.join(config.BASE_DIR, "scaler.joblib"))
print(f"Saved encoder & scaler to {config.BASE_DIR}")

# Train / val / test split (70/15/15)
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# For Conv1D + RNN, reshape to (samples, timesteps, channels).
# Treat each original feature as a timestep and use channels=1.
X_train_seq = np.expand_dims(X_train, axis=2)  # (N, features, 1)
X_val_seq = np.expand_dims(X_val, axis=2)
X_test_seq = np.expand_dims(X_test, axis=2)

INPUT_SHAPE = (X_train_seq.shape[1], X_train_seq.shape[2])  # (timesteps, channels)
print("Input shape for models:", INPUT_SHAPE)
print("Data preprocessing complete.")

########################################################################
# Helper utilities
########################################################################
LEARNING_RATE = config.LEARNING_RATE
EPOCHS = config.EPOCHS
BATCH_SIZE = config.BATCH_SIZE
PATIENCE = config.PATIENCE

def get_optimizer(name):
    name = name.lower()
    if name == "adamw":
        # use tf.keras.optimizers.AdamW
        return tf.keras.optimizers.AdamW(learning_rate=LEARNING_RATE)
    if name == "rmsprop":
        return RMSprop(learning_rate=LEARNING_RATE)
    print(f"Unknown optimizer '{name}', defaulting to AdamW.")
    return tf.keras.optimizers.AdamW(learning_rate=LEARNING_RATE)

def apply_activation_layer(x, activation_name):
    """Return a layer (call) that applies requested activation."""
    if activation_name == "leaky_relu":
        return layers.LeakyReLU()(x)
    # 'swish' is supported as 'swish' or use tf.nn.swish
    if activation_name == "swish":
        return layers.Activation(tf.nn.swish)(x)
    return layers.Activation(activation_name)(x)

def capture_model_summary(model):
    stream = io.StringIO()
    old_stdout = sys.stdout
    sys.stdout = stream
    model.summary()
    sys.stdout = old_stdout
    return stream.getvalue()

def save_history_plots(history, model_name, optimizer_name, activation_name):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14,5))
    ax1.plot(history.history.get('accuracy', []), label='train_acc')
    ax1.plot(history.history.get('val_accuracy', []), label='val_acc')
    ax1.set_title('Accuracy'); ax1.legend(); ax1.grid(True)
    ax2.plot(history.history.get('loss', []), label='train_loss')
    ax2.plot(history.history.get('val_loss', []), label='val_loss')
    ax2.set_title('Loss'); ax2.legend(); ax2.grid(True)
    plt.suptitle(f"{model_name} (Opt:{optimizer_name} Act:{activation_name})")
    safe = f"{model_name.replace(' ','_').replace('+','plus')}_{optimizer_name}_{activation_name}"
    filename = os.path.join(config.PLOTS_DIR, f"{safe}_curves.png")
    plt.savefig(filename)
    plt.close()
    return filename

def evaluate_and_save_cm(model, X_test, y_test, model_name, optimizer_name, activation_name):
    y_pred_proba = model.predict(X_test).flatten()
    y_pred = (y_pred_proba > 0.5).astype(int)
    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-Score": f1_score(y_test, y_pred, zero_division=0),
    }
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(f"CM - {model_name} (Opt:{optimizer_name} Act:{activation_name})")
    plt.xlabel("Predicted"); plt.ylabel("True")
    safe = f"{model_name.replace(' ','_').replace('+','plus')}_{optimizer_name}_{activation_name}"
    cm_filename = os.path.join(config.PLOTS_DIR, f"{safe}_confusion_matrix.png")
    plt.savefig(cm_filename)
    plt.close()
    return metrics, cm_filename

########################################################################
# Model builder: CNN + RNN (Conv1D -> BiLSTM)
########################################################################
def build_cnn_rnn_model(activation_name, optimizer_name, dropout=0.25):
    inputs = keras.Input(shape=INPUT_SHAPE)  # (timesteps, channels)
    x = inputs

    # Conv block(s)
    x = layers.Conv1D(filters=64, kernel_size=3, padding='same')(x)
    x = apply_activation_layer(x, activation_name)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Conv1D(filters=128, kernel_size=3, padding='same')(x)
    x = apply_activation_layer(x, activation_name)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(pool_size=2)(x)
    x = layers.Dropout(dropout)(x)

    # Recurrent block
    # Use Bidirectional LSTM; set return_sequences=False to flatten for Dense head
    x = layers.Bidirectional(layers.LSTM(128, return_sequences=False))(x)
    x = layers.Dropout(dropout)(x)

    x = layers.Dense(128)(x)
    x = apply_activation_layer(x, activation_name)
    x = layers.Dropout(dropout)(x)

    outputs = layers.Dense(1, activation='sigmoid')(x)  # always sigmoid
    model = keras.Model(inputs=inputs, outputs=outputs, name=f"CNN_RNN_{activation_name}_{optimizer_name}")
    opt = get_optimizer(optimizer_name)
    model.compile(optimizer=opt, loss='binary_crossentropy', metrics=['accuracy'])
    return model

########################################################################
# Train loop over optimizers and activations (8 experiments)
########################################################################
all_report_data = []
model_name = "CNN+RNN"

for optimizer_name in config.OPTIMIZERS_TO_TEST:
    for activation_name in config.ACTIVATIONS_TO_TEST:
        print("\n" + "#"*80)
        print(f"Training Experiment: {model_name} | Optimizer: {optimizer_name} | Activation: {activation_name}")
        print("#"*80)

        tf.keras.backend.clear_session()
        model = build_cnn_rnn_model(activation_name=activation_name, optimizer_name=optimizer_name, dropout=0.25)

        # Show summary
        summary_str = capture_model_summary(model)
        print(summary_str)

        # Callbacks
        early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)

        history = model.fit(
            X_train_seq, y_train,
            validation_data=(X_val_seq, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stopping],
            verbose=1
        )

        # Save model
        safe = f"{model_name.replace(' ','_').replace('+','plus')}_{optimizer_name}_{activation_name}"
        model_path = os.path.join(config.MODELS_DIR, f"{safe}_model.keras")
        model.save(model_path)
        print(f"Saved model to: {model_path}")

        # Save plots and evaluation
        curves_path = save_history_plots(history, model_name, optimizer_name, activation_name)
        metrics, cm_path = evaluate_and_save_cm(model, X_test_seq, y_test, model_name, optimizer_name, activation_name)

        report = {
            "experiment_name": f"{model_name} (Opt:{optimizer_name}, Act:{activation_name})",
            "summary": summary_str,
            "model_path": model_path,
            "plots": {"curves": curves_path, "confusion_matrix": cm_path},
            "metrics": metrics
        }
        all_report_data.append(report)

########################################################################
# Final report printout (table sorted by F1)
########################################################################
print("\n\n" + "="*80)
print("FINAL REPORT - ALL EXPERIMENTS")
print("="*80 + "\n")

for data in all_report_data:
    print(f"--- {data['experiment_name']} ---")
    for k, v in data['metrics'].items():
        print(f"{k}: {v:.4f}")
    print(f"Model: {data['model_path']}")
    print(f"Curves: {data['plots']['curves']}")
    print(f"Confusion Matrix: {data['plots']['confusion_matrix']}")
    print("-"*50)

# summary table
summary_rows = []
for d in all_report_data:
    m = d['metrics']
    summary_rows.append({
        "Experiment": d['experiment_name'],
        "Accuracy": m['Accuracy'],
        "Precision": m['Precision'],
        "Recall": m['Recall'],
        "F1-Score": m['F1-Score']
    })
results_df = pd.DataFrame(summary_rows).set_index("Experiment").sort_values("F1-Score", ascending=False)
print("\nSummary (sorted by F1-Score):\n")
print(results_df.round(4).to_string())
print("\nAll done. Models and plots saved to the directories defined in config2.py")

