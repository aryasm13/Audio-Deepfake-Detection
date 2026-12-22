# Import necessary libraries
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.models import Model # <-- Make sure Model is imported
from tensorflow.keras.optimizers import AdamW, RMSprop # <-- Import optimizers
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
import io
import sys
import os 
import config_rnn_transformer as config
import joblib 

# Create 'models' and 'plots' directories if they don't exist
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
    print(f"Please make sure it's located at: {config.DATASET_FILE}")
    exit()

# --- Data Cleaning and Encoding ---
if df.isnull().sum().sum() > 0:
    df.dropna(inplace=True)

X = df.drop('LABEL', axis=1)
y = df['LABEL']

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
joblib.dump(encoder, os.path.join(config.BASE_DIR, 'encoder.joblib'))

# --- Feature Scaling ---
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
joblib.dump(scaler, os.path.join(config.BASE_DIR, 'scaler.joblib'))

print(f"Scaler and Encoder saved to: {config.BASE_DIR}")

# --- Data Splitting ---
X_train, X_temp, y_train, y_temp = train_test_split(X_scaled, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

# --- Reshaping Data for Sequence Models ---
X_train_reshaped = np.expand_dims(X_train, axis=1)
X_val_reshaped = np.expand_dims(X_val, axis=1)
X_test_reshaped = np.expand_dims(X_test, axis=1)

print("Data preprocessing complete.")

##################################################################
## 2. Model Implementation
##################################################################
print("\n--- Step 2: Defining Models ---")

# --- Model Hyperparameters ---
INPUT_SHAPE = (X_train_reshaped.shape[1], X_train_reshaped.shape[2])
LEARNING_RATE = config.LEARNING_RATE
EPOCHS = config.EPOCHS
BATCH_SIZE = config.BATCH_SIZE
PATIENCE = config.PATIENCE

# --- Helper functions to build models dynamically ---
def get_optimizer(optimizer_name):
    """Returns an optimizer instance based on the name."""
    if optimizer_name == "AdamW":
        return AdamW(learning_rate=LEARNING_RATE)
    if optimizer_name == "RMSprop":
        return RMSprop(learning_rate=LEARNING_RATE)
    print(f"Warning: Optimizer '{optimizer_name}' not recognized. Defaulting to AdamW.")
    return AdamW(learning_rate=LEARNING_RATE)

def apply_activation(x, activation_name):
    """Applies the correct activation layer or function."""
    if activation_name == "leaky_relu":
        return layers.LeakyReLU()(x)
    return layers.Activation(activation_name)(x)


# --- Model 1: RNN (LSTM) ---
# --- DELETED ---

# --- Model 2: Transformer ---
# --- DELETED ---

# --- Model 3: Hybrid RNN + Transformer ---
# (And its required helper function)
def transformer_encoder(inputs, head_size, num_heads, ff_dim, dropout, activation_name):
    x = layers.MultiHeadAttention(key_dim=head_size, num_heads=num_heads, dropout=dropout)(inputs, inputs)
    x = layers.Dropout(dropout)(x)
    x = layers.LayerNormalization(epsilon=1e-6)(inputs + x)
    
    # Use selected activation in the feed-forward part
    ff_output = layers.Conv1D(filters=ff_dim, kernel_size=1)(x)
    ff_output = apply_activation(ff_output, activation_name) # Use helper
    
    ff_output = layers.Dropout(dropout)(ff_output)
    ff_output = layers.Conv1D(filters=inputs.shape[-1], kernel_size=1)(ff_output)
    return layers.LayerNormalization(epsilon=1e-6)(x + ff_output)

def build_hybrid_model(optimizer_name, activation_name, head_size=256, num_heads=4, ff_dim=4, dropout=0.25):
    inputs = keras.Input(shape=INPUT_SHAPE)
    x = layers.LSTM(128, return_sequences=True)(inputs)
    x = layers.Dropout(dropout)(x)
    
    # Pass activation_name to the encoder
    x = transformer_encoder(x, head_size, num_heads, ff_dim, dropout, activation_name)
    
    x = layers.GlobalAveragePooling1D(data_format="channels_first")(x)
    
    # Use selected activation in the final Dense layer
    x = layers.Dense(128)(x)
    x = apply_activation(x, activation_name) # Use helper
    
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation='sigmoid')(x) # Output is always sigmoid
    model = keras.Model(inputs, outputs)
    model.compile(optimizer=get_optimizer(optimizer_name), # Use selected optimizer
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model

print("RNN+Transformer model defined.")

##################################################################
## 3. Modified Helper Functions
##################################################################

def capture_model_summary(model):
    """Captures the model summary as a string."""
    stream = io.StringIO()
    sys.stdout = stream
    model.summary()
    sys.stdout = sys.__stdout__
    summary_string = stream.getvalue()
    return summary_string

def save_history_plots(history, model_name, optimizer_name, activation_name):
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
    
    plot_title = f"{model_name} (Opt: {optimizer_name}, Act: {activation_name})"
    plt.suptitle(f'Training Curves for {plot_title}', fontsize=16)
    
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    # Create a unique filename
    filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_{optimizer_name}_{activation_name}_curves.png")
    
    plt.savefig(filename)
    plt.close() 
    return filename

def evaluate_and_save_cm(model, model_name, optimizer_name, activation_name):
    """Evaluates the model and saves the confusion matrix plot to the 'plots' folder."""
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
    plot_title = f"CM - {model_name} (Opt: {optimizer_name}, Act: {activation_name})"
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=encoder.classes_, yticklabels=encoder.classes_)
    plt.title(plot_title)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    # Create a unique filename
    cm_filename = os.path.join(config.PLOTS_DIR, f"{safe_name}_{optimizer_name}_{activation_name}_confusion_matrix.png")
    
    plt.savefig(cm_filename)
    plt.close()
    
    return metrics, cm_filename

def train_and_collect_results(model, model_name, optimizer_name, activation_name):
    """Trains a model, saves it, and collects all relevant results."""
    
    experiment_name = f"{model_name} (Opt: {optimizer_name}, Act: {activation_name})"
    print(f"\n--- Training {experiment_name} ---")
    
    model_summary = capture_model_summary(model)
    early_stopping = keras.callbacks.EarlyStopping(monitor='val_loss', patience=PATIENCE, restore_best_weights=True)
    
    history = model.fit(
        X_train_reshaped, y_train,
        epochs=EPOCHS, batch_size=BATCH_SIZE,
        validation_data=(X_val_reshaped, y_val),
        callbacks=[early_stopping], verbose=1
    )
    
    print(f"\n--- Saving {experiment_name} ---")
    
    safe_name = model_name.replace(" ", "_").replace("(", "").replace(")", "").replace("+", "plus")
    # Create a unique filename
    model_filename = os.path.join(config.MODELS_DIR, f"{safe_name}_{optimizer_name}_{activation_name}_model.keras")
    
    model.save(model_filename)
    print(f"Model saved to: {model_filename}")
    
    print(f"--- Evaluating {experiment_name} ---")
    plot_filename = save_history_plots(history, model_name, optimizer_name, activation_name)
    metrics, cm_filename = evaluate_and_save_cm(model, model_name, optimizer_name, activation_name)
    
    return {
        "summary": model_summary,
        "plots": {"curves": plot_filename, "confusion_matrix": cm_filename},
        "metrics": metrics,
        "model_path": model_filename,
        "experiment_name": experiment_name # Store the full name
    }

##################################################################
## 4. Execution and Report Generation
##################################################################

# This dictionary will hold all experiment data
all_report_data = []
model_name = "RNN+Transformer" # <-- We only have one model type now

# Loop over every optimizer and activation from your config file
for optimizer_name in config.OPTIMIZERS_TO_TEST:
    for activation_name in config.ACTIVATIONS_TO_TEST:
        
        print("\n" + "#"*80)
        print(f"### STARTING EXPERIMENT: {model_name} (Opt: {optimizer_name}, Act: {activation_name}) ###")
        print("#"*80)
        
        # Build the model with the current experiment's settings
        tf.keras.backend.clear_session()
        
        model = build_hybrid_model(optimizer_name, activation_name)
        
        # Run and collect data for this one model
        result = train_and_collect_results(model, model_name, optimizer_name, activation_name)
        all_report_data.append(result)


def generate_final_report(all_report_data):
    """Prints the final formatted report to the console."""
    
    print("\n\n" + "="*80)
    print(" " * 25 + "DEEPFAKE AUDIO DETECTION REPORT (ALL EXPERIMENTS)")
    print("="*80)

    for data in all_report_data:
        print(f"\n\n--- Experiment: {data['experiment_name']} ---\n")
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
    print(" " * 24 + "OVERALL COMPARATIVE PERFORMANCE SUMMARY")
    print("="*80 + "\n")

    # Build a list of metrics and names for the final summary table
    summary_data = []
    for data in all_report_data:
        metrics = data['metrics']
        summary_data.append({
            "Experiment": data['experiment_name'],
            "Accuracy": metrics['Accuracy'],
            "Precision": metrics['Precision'],
            "Recall": metrics['Recall'],
            "F1-Score": metrics['F1-Score']
        })
    
    results_df = pd.DataFrame(summary_data)
    results_df = results_df.set_index("Experiment")
    
    # Sort by F1-Score to see the best model on top
    results_df = results_df.sort_values(by="F1-Score", ascending=False)
    
    print(results_df.round(4).to_string())
    print("\n" + "="*80)
    

# --- Generate the Final Report ---
generate_final_report(all_report_data)

