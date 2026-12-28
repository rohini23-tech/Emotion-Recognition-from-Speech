
import os
import pandas as pd

# Dataset folder
DATASET_PATH = "data/RAVDESS"

# Emotion codes
emotion_map = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}

records = []

print("Scanning RAVDESS dataset...")

# Check dataset path
if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        "RAVDESS folder not found! Check data/RAVDESS path."
    )

# Scan Actor folders
for actor in sorted(os.listdir(DATASET_PATH)):

    actor_path = os.path.join(DATASET_PATH, actor)

    if not os.path.isdir(actor_path):
        continue

    for filename in sorted(os.listdir(actor_path)):

        if not filename.lower().endswith(".wav"):
            continue

        parts = filename.split("-")

        # RAVDESS speech-only recordings
        if len(parts) != 7:
            continue

        if parts[0] != "03" or parts[1] != "01":
            continue

        emotion_code = parts[2]
        emotion = emotion_map.get(emotion_code)

        if emotion is None:
            continue

        records.append({
            "file_path": os.path.join(actor_path, filename),
            "filename": filename,
            "actor": actor,
            "emotion": emotion
        })

# Convert records into DataFrame
df = pd.DataFrame(records)

if df.empty:
    raise ValueError(
        "No audio files found. Please check your dataset folders."
    )

# Save metadata
os.makedirs("outputs", exist_ok=True)

df.to_csv(
    "outputs/dataset_metadata.csv",
    index=False
)

print("\nDataset loaded successfully!")
print("Total audio files:", len(df))

print("\nEmotion distribution:")
print(df["emotion"].value_counts().sort_index())

print("\nMetadata saved at outputs/dataset_metadata.csv")
