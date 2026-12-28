
import os
import numpy as np
import pandas as pd
import librosa

# --------------------------------
# CONFIGURATION
# --------------------------------

METADATA_PATH = "outputs/dataset_metadata.csv"
OUTPUT_FOLDER = "features"

SAMPLE_RATE = 22050
N_MFCC = 40
MAX_LENGTH = 160

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --------------------------------
# LOAD DATASET METADATA
# --------------------------------

if not os.path.exists(METADATA_PATH):
    raise FileNotFoundError(
        "Metadata not found! Run extract_features.py first."
    )

df = pd.read_csv(METADATA_PATH)

features = []
labels = []
actors = []

print("Starting MFCC feature extraction...")
print("Total audio files:", len(df))

# --------------------------------
# EXTRACT MFCC FEATURES
# --------------------------------

for index, row in df.iterrows():

    file_path = row["file_path"]
    emotion = row["emotion"]
    actor = row["actor"]

    try:
        # Load audio
        audio, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            mono=True,
            duration=5.0
        )

        # Extract 40 MFCC coefficients
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=2048,
            hop_length=512
        )

        # Make all features the same length
        if mfcc.shape[1] < MAX_LENGTH:

            padding = MAX_LENGTH - mfcc.shape[1]

            mfcc = np.pad(
                mfcc,
                ((0, 0), (0, padding)),
                mode="constant"
            )

        else:
            mfcc = mfcc[:, :MAX_LENGTH]

        features.append(mfcc)
        labels.append(emotion)
        actors.append(actor)

    except Exception as error:
        print(f"\nError processing {file_path}: {error}")

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(df)} files")

# --------------------------------
# SAVE EXTRACTED FEATURES
# --------------------------------

if not features:
    raise ValueError("No MFCC features were extracted.")

X = np.array(features, dtype=np.float32)
y = np.array(labels)
actor_ids = np.array(actors)

np.savez_compressed(
    os.path.join(OUTPUT_FOLDER, "mfcc_dataset.npz"),
    X=X,
    y=y,
    actors=actor_ids
)

print("\nMFCC extraction completed!")
print("Feature shape:", X.shape)
print("Labels shape:", y.shape)
print("Successful recordings:", len(X))

print("\nSaved at: features/mfcc_dataset.npz")
