# drashya_predict.py
# Prediction script that loads 8 CNN+RNN models saved as:
#   models/sweep/cnn_rnn/CNNplusRNN_{OPT}_{ACT}_model.keras
# and saves spectrograms / plots under results/predictions

import os
import sys
import warnings
import joblib
import numpy as np
import pandas as pd
import librosa
import librosa.display
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings('ignore')

# --- Repository paths ---
# Everything is resolved from the repo root, so the script works from a clone.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_DIR = REPO_ROOT

MODELS_DIR = os.path.join(REPO_ROOT, "models", "sweep", "cnn_rnn")
PLOTS_DIR = os.path.join(REPO_ROOT, "results", "predictions")
SCALER_PATH = os.path.join(REPO_ROOT, "models", "scaler.joblib")
ENCODER_PATH = os.path.join(REPO_ROOT, "models", "encoder.joblib")

# Experiment definitions (8 models)
OPTIMIZERS = ["AdamW", "RMSprop"]
ACTIVATIONS = ["relu", "leaky_relu", "swish", "tanh"]

# Ensure directories exist
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

def extract_features(file_path):
    """
    Extract the same 26 audio features used for training:
    chroma_stft, rms, spectral_centroid, spectral_bandwidth, rolloff,
    zero_crossing_rate, and 20 MFCC means = total 26 features.
    """
    try:
        y, sr = librosa.load(file_path, sr=22050)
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
        print(f"Error extracting features from {file_path}: {e}")
        return None

def display_and_save_spectrogram(file_path, original_filename):
    """
    Generate and save mel-spectrogram image for quick inspection.
    """
    try:
        y, sr = librosa.load(file_path, sr=22050)
        S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128, fmax=8000)
        S_dB = librosa.power_to_db(S, ref=np.max)
        plt.figure(figsize=(7,5))
        librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', cmap='magma')
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"Mel-Spectrogram: {original_filename}")
        plt.xlabel("Time (s)"); plt.ylabel("Frequency (Hz)")
        save_path = os.path.join(PLOTS_DIR, "LAST_PREDICTION_SPECTROGRAM.png")
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0.1)
        plt.close()
        print(f"Spectrogram saved to: {save_path}")
    except Exception as e:
        print(f"Error creating spectrogram: {e}")

def load_all_models():
    """
    Loads all 8 CNN+RNN models if present. Return dict mapping display-name->model.
    Model filename pattern (as used in training script):
        CNNplusRNN_{OPT}_{ACT}_model.keras
    """
    print("--- Loading models from:", MODELS_DIR, "---")
    loaded = {}
    for opt in OPTIMIZERS:
        for act in ACTIVATIONS:
            display_name = f"CNN+RNN ({opt}, {act})"
            filename = f"CNNplusRNN_{opt}_{act}_model.keras"
            model_path = os.path.join(MODELS_DIR, filename)
            if not os.path.exists(model_path):
                print(f"[MISSING] {filename}")
                continue
            try:
                # Load with compile=False to avoid optimizer / custom object issues
                model = keras.models.load_model(model_path, compile=False)
                loaded[display_name] = model
                print(f"[LOADED] {filename}")
            except Exception as e:
                print(f"[ERROR LOADING] {filename} -> {e}")
    if not loaded:
        print("\nNo models loaded. Please ensure the 8 .keras files are in:", MODELS_DIR)
    return loaded

def format_proba(x):
    try:
        return float(x)
    except:
        return np.nan

def main():
    # Expect exactly 2 args: temp_file_path and original_filename
    if len(sys.argv) != 3:
        print(f"Usage: python {os.path.basename(sys.argv[0])} <temp_file_path> <original_filename>")
        sys.exit(1)
    temp_file = sys.argv[1]
    original_fname = sys.argv[2]

    # Load models, scaler, encoder
    models = load_all_models()
    if not models:
        sys.exit(1)

    try:
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        print(f"Could not load scaler at {SCALER_PATH}: {e}")
        sys.exit(1)

    try:
        encoder = joblib.load(ENCODER_PATH)
    except Exception as e:
        # If encoder missing, we can still return 0/1 numeric prediction
        print(f"Warning: Could not load encoder at {ENCODER_PATH}: {e}")
        encoder = None

    # Spectrogram
    display_and_save_spectrogram(temp_file, original_fname)

    # Extract features
    features = extract_features(temp_file)
    if features is None:
        print("Feature extraction failed. Exiting.")
        # Clean up then exit
        if os.path.exists(temp_file):
            os.remove(temp_file)
        sys.exit(1)

    # Scale features and reshape for model: (1, timesteps, channels)
    features_2d = features.reshape(1, -1)
    try:
        features_scaled = scaler.transform(features_2d)
    except Exception as e:
        print(f"Error scaling features: {e}")
        sys.exit(1)

    # reshape consistent with training script: expand dims axis=1 -> (1, timesteps, channels)
    final_input = np.expand_dims(features_scaled, axis=1)

    # Run predictions
    results = []
    print("\nRunning predictions with loaded models...\n")
    for name, model in models.items():
        try:
            pred = model.predict(final_input, verbose=0)
            # Normalise prediction extraction (handles shapes like (1,1) or (1,))
            proba = None
            arr = np.asarray(pred)
            if arr.size == 1:
                proba = float(arr.flatten()[0])
            else:
                # fallback: take first element's first value
                proba = float(arr[0].flatten()[0])
        except Exception as e:
            print(f"[PRED ERROR] {name}: {e}")
            proba = np.nan

        label = None
        if not np.isnan(proba):
            predicted_binary = int(proba > 0.5)
            if encoder is not None and isinstance(encoder, LabelEncoder):
                try:
                    label = encoder.inverse_transform([predicted_binary])[0]
                except Exception:
                    label = str(predicted_binary)
            else:
                label = str(predicted_binary)
        else:
            label = "Error"

        results.append({
            "Model": name,
            "Prediction_Label": label,
            "Confidence": format_proba(proba)
        })

    # Build results table
    df = pd.DataFrame(results)
    if not df.empty:
        df['Confidence'] = df['Confidence'].map(lambda x: f"{x:.4f}" if not pd.isna(x) else "nan")
    print("\n" + "="*80)
    print(" " * 24 + "DRASHYA'S 8-MODEL PREDICTION RESULT")
    print("="*80)
    print(f"File: {original_fname}\n")
    print(df.to_string(index=False))
    print("\n" + "="*80)

    # Optionally save results CSV to plots directory for record
    csv_path = os.path.join(PLOTS_DIR, f"prediction_results_{os.path.splitext(os.path.basename(original_fname))[0]}.csv")
    try:
        df.to_csv(csv_path, index=False)
        print(f"Saved combined results to: {csv_path}")
    except Exception as e:
        print(f"Could not save results CSV: {e}")

    # Cleanup temp files
    try:
        if os.path.exists(temp_file):
            os.remove(temp_file)
            print(f"Removed temporary file: {temp_file}")
    except Exception:
        pass

if __name__ == "__main__":
    main()
