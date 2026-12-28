
import os
import numpy as np
import tensorflow as tf

from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Flatten,
    Dense, Dropout, BatchNormalization
)
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

print("Loading MFCC dataset...")

dataset = np.load("features/mfcc_dataset.npz")

X = dataset["X"].astype("float32")
y = dataset["y"].astype(str)
actors = dataset["actors"].astype(str)

encoder = LabelEncoder()
y_encoded = encoder.fit_transform(y)
y_categorical = to_categorical(y_encoded)

train_idx, val_idx, test_idx = [], [], []

for i, actor in enumerate(actors):
    actor_number = int(actor.split("_")[-1])

    if actor_number in [5, 10, 15, 20]:
        test_idx.append(i)
    elif actor_number in [4, 9, 14, 19]:
        val_idx.append(i)
    else:
        train_idx.append(i)

X_train = X[train_idx]
X_val = X[val_idx]
X_test = X[test_idx]

# Normalize using training data only
mean = X_train.mean(axis=(0, 2), keepdims=True)
std = X_train.std(axis=(0, 2), keepdims=True) + 1e-8

X_train = (X_train - mean) / std
X_val = (X_val - mean) / std
X_test = (X_test - mean) / std

X_train = X_train[..., np.newaxis]
X_val = X_val[..., np.newaxis]
X_test = X_test[..., np.newaxis]

y_train = y_categorical[train_idx]
y_val = y_categorical[val_idx]
y_test = y_categorical[test_idx]

y_test_labels = y_encoded[test_idx]

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))

model = Sequential([
    tf.keras.layers.Input(shape=(40, 160, 1)),

    Conv2D(32, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Conv2D(64, (3, 3), activation="relu", padding="same"),
    BatchNormalization(),
    MaxPooling2D((2, 2)),

    Flatten(),
    Dense(128, activation="relu"),
    Dropout(0.5),
    Dense(len(encoder.classes_), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

callbacks = [
    EarlyStopping(
        monitor="val_loss",
        patience=6,
        restore_best_weights=True
    ),
    ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=0.00001
    )
]

print("\nStarting improved CNN training...")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=30,
    batch_size=16,
    callbacks=callbacks,
    shuffle=True,
    verbose=1
)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

print("\nImproved Test Accuracy:", round(accuracy * 100, 2), "%")

predictions = model.predict(X_test, verbose=0)
predicted_labels = np.argmax(predictions, axis=1)

print("\nClassification Report:")
print(classification_report(
    y_test_labels,
    predicted_labels,
    labels=np.arange(len(encoder.classes_)),
    target_names=encoder.classes_,
    zero_division=0
))

os.makedirs("models", exist_ok=True)

model.save("models/speech_emotion_cnn.keras")
np.save("models/label_classes.npy", encoder.classes_)
np.savez("models/normalization_stats.npz", mean=mean, std=std)

print("\nImproved CNN model saved successfully!")
