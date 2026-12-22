
import pandas as pd
import numpy as np
import librosa
import os
import sys
from tqdm import tqdm

# --- CONFIGURATION ---
# Resolved from the repo root so the script works from a clone.
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# WARNING: this script APPENDS to the dataset and overwrites it in place.
DATASET_FILE = os.path.join(REPO_ROOT, "data", "DATASET-balanced.csv")
# Define the 26 features your model expects, in the correct order.
COLUMN_NAMES = [
    'chroma_stft', 'rms', 'spectral_centroid', 'spectral_bandwidth', 'rolloff', 
    'zero_crossing_rate'
] + [f'mfcc{i}' for i in range(1, 21)]

# List of valid audio file extensions
VALID_EXTENSIONS = ('.wav', '.mp3', '.flac', '.m4a')
# ---------------------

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

def main():
    print("--- Audio Feature Extractor for Dataset Update ---")
    
    # 1. Get folder path from user
    folder_path = input("Enter the path to the folder containing your audio files: ")
    if not os.path.isdir(folder_path):
        print(f"Error: Folder not found at '{folder_path}'")
        sys.exit(1)

    # 2. Get label from user
    label = ""
    while label not in ("REAL", "FAKE"):
        label = input("What label should these files have (REAL or FAKE): ").upper()
        if label not in ("REAL", "FAKE"):
            print("Invalid label. Please enter 'REAL' or 'FAKE'.")

    # 3. Find and process audio files
    new_features_list = []
    print(f"Processing audio files in '{folder_path}' as '{label}'...")
    
    file_list = [f for f in os.listdir(folder_path) if f.lower().endswith(VALID_EXTENSIONS)]
    
    if not file_list:
        print("No valid audio files found in that folder.")
        sys.exit(0)

    for filename in tqdm(file_list, desc="Extracting features"):
        file_path = os.path.join(folder_path, filename)
        features = extract_features(file_path)
        if features is not None:
            new_features_list.append(features)

    if not new_features_list:
        print("No features were extracted.")
        sys.exit(0)

    # 4. Create a new DataFrame for the new data
    new_df = pd.DataFrame(new_features_list, columns=COLUMN_NAMES)
    new_df['LABEL'] = label
    
    print(f"\nSuccessfully extracted features from {len(new_df)} files.")

    # 5. Load the existing CSV
    try:
        old_df = pd.read_csv(DATASET_FILE)
        print(f"Loaded existing dataset. Original size: {old_df.shape[0]} samples.")
        
        # 6. Combine old and new DataFrames
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        print(f"New combined dataset size: {combined_df.shape[0]} samples.")
        
    except FileNotFoundError:
        print(f"'{DATASET_FILE}' not found. Creating a new file.")
        combined_df = new_df

    # 7. Save the updated CSV
    combined_df.to_csv(DATASET_FILE, index=False)
    print(f"\nSuccessfully saved updated dataset to '{DATASET_FILE}'!")

if __name__ == "__main__":
    main()
