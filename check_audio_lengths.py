
import os
import librosa
import numpy as np

root = "data/RAVDESS"

frame_lengths = []

print("Checking original audio lengths...")

for actor_folder in sorted(os.listdir(root)):
    actor_path = os.path.join(root, actor_folder)

    if not os.path.isdir(actor_path):
        continue

    for filename in os.listdir(actor_path):
        if filename.endswith(".wav"):
            filepath = os.path.join(actor_path, filename)

            parts = filename.split("-")

            # Speech-only recordings
            if parts[0] == "03" and parts[1] == "01":
                audio, sr = librosa.load(filepath, sr=22050, mono=True)

                mfcc = librosa.feature.mfcc(
                    y=audio,
                    sr=sr,
                    n_mfcc=40,
                    n_fft=2048,
                    hop_length=512
                )

                frame_lengths.append(mfcc.shape[1])

print("\nTotal recordings:", len(frame_lengths))
print("Minimum frames:", min(frame_lengths))
print("Maximum frames:", max(frame_lengths))
print("Average frames:", round(np.mean(frame_lengths), 2))
print("Recordings below 216 frames:", sum(x < 216 for x in frame_lengths))
print("Recordings equal to 216 frames:", sum(x == 216 for x in frame_lengths))
print("Recordings above 216 frames:", sum(x > 216 for x in frame_lengths))
