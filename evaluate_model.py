
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

data = np.load("features/mfcc_dataset.npz")

X = data["X"].astype("float32")
y = data["y"].astype(str)
actors = data["actors"].astype(str)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)

# Same actor-based test split
test_idx = []

for i, actor in enumerate(actors):
    actor_number = int(actor.split("_")[-1])

    if actor_number in [5, 10, 15, 20]:
        test_idx.append(i)

X_test = X[test_idx]
y_test = y_encoded[test_idx]

# Load training normalization statistics
stats = np.load("models/normalization_stats.npz")
mean = stats["mean"]
std = stats["std"]

X_test = (X_test - mean) / std
X_test = X_test[..., np.newaxis]

# Load trained model
model = tf.keras.models.load_model(
    "models/speech_emotion_cnn.keras"
)

predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

cm = confusion_matrix(
    y_test,
    predicted_labels,
    labels=np.arange(len(encoder.classes_))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Purples",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Speech Emotion Recognition - Confusion Matrix")
plt.xlabel("Predicted Emotion")
plt.ylabel("Actual Emotion")
plt.tight_layout()

plt.savefig("confusion_matrix.png")
plt.show()

print("Confusion matrix saved successfully!")
print("\nEmotion order:", encoder.classes_)
