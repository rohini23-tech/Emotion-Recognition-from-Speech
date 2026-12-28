
import numpy as np
from collections import Counter

data = np.load("features/mfcc_dataset.npz")

X = data["X"]
y = data["y"].astype(str)
actors = data["actors"].astype(str)

print("FEATURE SHAPE:", X.shape)
print("LABEL SHAPE:", y.shape)

print("\nEMOTION DISTRIBUTION:")
print(Counter(y))

print("\nACTOR DISTRIBUTION:")
print(Counter(actors))

print("\nUNIQUE LABELS:")
print(np.unique(y))

print("\nFEATURE CHECK:")
print("Minimum:", np.min(X))
print("Maximum:", np.max(X))
print("Mean:", np.mean(X))
print("Standard deviation:", np.std(X))

print("\nSAMPLE LABEL AND ACTOR:")
for i in range(10):
    print(y[i], actors[i])
