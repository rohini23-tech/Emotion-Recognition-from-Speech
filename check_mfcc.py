
import numpy as np
import matplotlib.pyplot as plt

data = np.load("features/mfcc_dataset.npz")

X = data["X"]
y = data["y"].astype(str)

# Select one recording for each emotion
emotions = np.unique(y)

plt.figure(figsize=(14, 12))

for i, emotion in enumerate(emotions):
    index = np.where(y == emotion)[0][0]

    plt.subplot(4, 2, i + 1)
    plt.imshow(X[index], aspect="auto", origin="lower", cmap="viridis")
    plt.title(f"Emotion: {emotion}")
    plt.xlabel("Time Frames")
    plt.ylabel("MFCC Coefficients")
    plt.colorbar()

plt.tight_layout()
plt.savefig("mfcc_visualization.png")
plt.show()

print("MFCC visualization saved successfully!")
