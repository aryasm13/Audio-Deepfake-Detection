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

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Repository paths ---
# Everything is resolved from the repo root, so the script works from a clone.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RNN_TRANSFORMER_MODEL_PATH = os.path.join(REPO_ROOT, "models", "best", "rnn_transformer.keras")
CNN_RNN_MODEL_PATH = os.path.join(REPO_ROOT, "models", "best", "cnn_rnn.keras")
CNN_GRU_MODEL_PATH = os.path.join(REPO_ROOT, "models", "best", "cnn_gru.keras")
SCALER_PATH = os.path.join(REPO_ROOT, "models", "scaler.joblib")
ENCODER_PATH = os.path.join(REPO_ROOT, "models", "encoder.joblib")
PLOTS_DIR = os.path.join(REPO_ROOT, "results", "predictions")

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


def main():
    # --- 1. Get Filenames from Command-Line Arguments ---
    if len(sys.argv) != 3:
        print("Error: This script is intended to be run by the 'Upload & Predict' cell.")
        print(f"Usage: python {sys.argv[0]} <temp_file_path> <original_filename>")
        sys.exit(1)
        
    temp_file_path = sys.argv[1]
    original_filename = sys.argv[2]
    
    # --- 2. Load Saved Models and Scalers ---
    print("--- Loading models and scalers... ---")
    try:
        model_arya = keras.models.load_model(RNN_TRANSFORMER_MODEL_PATH)
        model_drashya = keras.models.load_model(CNN_RNN_MODEL_PATH)
        model_tharun = keras.models.load_model(CNN_GRU_MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        encoder = joblib.load(ENCODER_PATH)
        print("Successfully loaded Arya's, Drashya's, and Tharun's Models, scaler, and encoder.")
    except Exception as e:
        print(f"--- ERROR LOADING FILES ---")
        print("Make sure the models/best folder exists and holds the three .keras files.")
        print(f"Looking for: {RNN_TRANSFORMER_MODEL_PATH}")
        print(f"Looking for: {CNN_RNN_MODEL_PATH}")
        print(f"Looking for: {CNN_GRU_MODEL_PATH}")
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
            
            # 3. Reshape for the models
            # Shape for Arya's (RNN/Transformer) model: (1, 1, 26)
            features_for_arya = np.expand_dims(new_features_scaled, axis=1)
            
            # Shape for Drashya's & Tharun's (CNN) models: (1, 26, 1)
            features_for_cnn = new_features_scaled.reshape((1, 26, 1))

            
            # --- 4. Make Prediction (Model 1: Arya) ---
            proba_arya = model_arya.predict(features_for_arya)[0][0]
            label_arya = encoder.inverse_transform([int(proba_arya > 0.5)])[0]
            
            
            # --- 5. Make Prediction (Model 2: Drashya) ---
            proba_drashya = model_drashya.predict(features_for_cnn)[0][0]
            label_drashya = encoder.inverse_transform([int(proba_drashya > 0.5)])[0]
            
            # --- 6. Make Prediction (Model 3: Tharun) ---
            proba_tharun = model_tharun.predict(features_for_cnn)[0][0]
            label_tharun = encoder.inverse_transform([int(proba_tharun > 0.5)])[0]

            
            # 7. Show the combined result
            print("\n" + "="*45)
            print("           TRI-MODEL PREDICTION RESULT")
            print("="*45)
            print(f"File: {original_filename}\n")
            
            print("--- Arya's Best Model (RNN+Transformer) ---")
            print(f"Prediction: {label_arya}")
            print(f"Confidence (0=FAKE, 1=REAL): {proba_arya:.4f}\n")
            
            print("--- Drashya's Best Model (CNN+RNN) ---")
            print(f"Prediction: {label_drashya}")
            print(f"Confidence (0=FAKE, 1=REAL): {proba_drashya:.4f}\n")
            
            print("--- Tharun's Best Model (CNN+GRU) ---")
            print(f"Prediction: {label_tharun}")
            print(f"Confidence (0=FAKE, 1=REAL): {proba_tharun:.4f}")
            print("="*45)
            
    finally:
        # --- 8. Clean up ---
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)
            print(f"Cleaned up temporary file '{temp_file_path}'.")

if __name__ == "__main__":
    main()

