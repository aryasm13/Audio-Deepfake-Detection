# Import necessary libraries
import tensorflow as tf
from tensorflow import keras
import joblib
import librosa
import librosa.display
import numpy as np
import os
import sys
import warnings
import matplotlib.pyplot as plt
import pandas as pd

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Base Project Path ---
# Assumes this script is in the /code/ folder
BASE_DIR = "/content/drive/My Drive/AI_PROJECT_DEPLOY/code/"

# --- File Paths ---
MODELS_DIR = os.path.join(BASE_DIR, "models/arya")
PLOTS_DIR = os.path.join(BASE_DIR, "plots/arya")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
ENCODER_PATH = os.path.join(BASE_DIR, "encoder.joblib")

# --- Define the 8 experiments you ran ---
# This script will load all 8 models
OPTIMIZERS = ["AdamW", "RMSprop"]
ACTIVATIONS = ["relu", "leaky_relu", "swish", "tanh"]

# Create 'plots' directory if it doesn't exist
os.makedirs(PLOTS_DIR, exist_ok=True)

def extract_features(file_path):
    """
    Extracts the 26 audio features from a file, matching the training data.
    """
    try:
        y, sr = librosa.load(file_path, sr=22050)
        
        # Extract all 26 features (matching your CSV)
        chroma_stft = np.mean(librosa.feature.chroma_stft(y=y, sr=sr))
        rms = np.mean(librosa.feature.rms(y=y))
        spec_cent = np.mean(librosa.feature.spectral_centroid(y=y, sr=sr))
        spec_bw = np.mean(librosa.feature.spectral_bandwidth(y=y, sr=sr))
        rolloff = np.mean(librosa.feature.spectral_rolloff(y=y, sr=sr))
        zcr = np.mean(librosa.feature.zero_crossing_rate(y=y))
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
        mfccs_mean = np.mean(mfccs, axis=1)
        
        feature_vector = np.hstack([
            chroma_stft, rms, spec_cent, spec_bw, rolloff, zcr, mfccs_mean
        ])
        
        return feature_vector

    except Exception as e:
        print(f"Error processing {file_path}: {e}")
        return None

def display_and_save_spectrogram(file_path, original_filename):
    """
    Generates, saves, and displays a Mel-Spectrogram for the input audio.
    """
    print(f"\n--- Generating Spectrogram for {original_filename} ---")
    try:
        y, sr = librosa.load(file_path, sr=22050)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(7, 5))
        librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"Mel-Spectrogram of: {original_filename}")
        plt.xlabel("Time (seconds)")
        plt.ylabel("Frequency (Hz)")
        
        save_path = os.path.join(PLOTS_DIR, "LAST_PREDICTION_SPECTROGRAM.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        print(f"Spectrogram saved to: {save_path}")
        plt.show() # Display the plot in Colab
        
    except Exception as e:
        print(f"Error creating spectrogram: {e}")

def load_all_models():
    """
    Loads all 8 of your RNN+Transformer models into a dictionary.
    """
    print("--- Loading all 8 RNN+Transformer models... ---")
    loaded_models = {}
    
    for opt in OPTIMIZERS:
        for act in ACTIVATIONS:
            # This name format matches what your training script saved
            model_name = f"RNN+Transformer ({opt}, {act})"
            safe_name = "RNNplusTransformer" # Based on your training script
            filename = f"{safe_name}_{opt}_{act}_model.keras"
            model_path = os.path.join(MODELS_DIR, filename)
            
            try:
                model = keras.models.load_model(model_path)
                loaded_models[model_name] = model
                print(f"Successfully loaded: {filename}")
            except Exception as e:
                print(f"--- ERROR LOADING MODEL ---")
                print(f"Could not load: {model_path}")
                print(f"Error details: {e}")
                
    if not loaded_models:
        print("\n--- FATAL ERROR ---")
        print("No models were loaded. Please check your 'models' folder.")
        sys.exit(1)
        
    return loaded_models

def main():
    # --- 1. Get Filenames from Command-Line Arguments ---
    if len(sys.argv) != 3:
        print("Error: This script is intended to be run by the 'Upload & Predict' cell.")
        print(f"Usage: python {sys.argv[0]} <temp_file_path> <original_filename>")
        sys.exit(1)
        
    temp_file_path = sys.argv[1]
    original_filename = sys.argv[2]
    
    # --- 2. Load Scalers and All Models ---
    try:
        loaded_models = load_all_models()
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        print("\nSuccessfully loaded all models, scaler, and encoder.")
    except Exception as e:
        print(f"Error loading scaler/encoder. Make sure these files are at {BASE_DIR}:")
        print(f"- {SCALER_PATH}")
        print(f"- {ENCODER_PATH}")
        print(f"Error details: {e}")
        sys.exit(1)

    # --- 3. Process the Uploaded File ---
    try:
        # Step 3a: Display the spectrogram
        display_and_save_spectrogram(temp_file_path, original_filename)
        
        # Step 3b: Extract features for the models
        print(f"\nExtracting features for prediction...")
        new_features = extract_features(temp_file_path)
        
        if new_features is not None:
            # 1. Reshape for scaler
            new_features_2d = new_features.reshape(1, -1)
            
            # 2. Scale the features
            new_features_scaled = scaler.transform(new_features_2d)
            
            # 3. Reshape for the models (all 8 models use this shape)
            final_features = np.expand_dims(new_features_scaled, axis=1)
            
            # --- 4. Run All 8 Predictions ---
            prediction_results = []
            
            print("\nRunning predictions...")
            for model_name, model in loaded_models.items():
                proba = model.predict(final_features, verbose=0)[0][0]
                label = encoder.inverse_transform([int(proba > 0.5)])[0]
                
                prediction_results.append({
                    "Model": model_name,
                    "Prediction": label,
                    "Confidence (0=FAKE, 1=REAL)": proba
                })

            # --- 5. Show the combined result table ---
            print("\n" + "="*80)
            print(" " * 24 + "ARYA'S 8-MODEL PREDICTION RESULT")
            print("="*80)
            print(f"File: {original_filename}\n")
            
            results_df = pd.DataFrame(prediction_results)
            results_df['Confidence (0=FAKE, 1=REAL)'] = results_df['Confidence (0=FAKE, 1=REAL)'].map('{:.4f}'.format)
            
            print(results_df.to_string(index=False))
            print("\n" + "="*80)
            
    finally:
        # --- 6. Clean up ---
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print(f"Cleaned up temporary file '{temp_file_path}'.")
        
        if os.path.exists(original_filename):
            os.remove(original_filename)
            print(f"Cleaned up original uploaded file '{original_filename}'.")

if __name__ == "__main__":
    main()
