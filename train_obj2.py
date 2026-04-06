import os
import sys
import numpy as np
import tensorflow as tf

# --------------------------------------------------
# Path fix
# --------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from video_utils import extract_frames
# --------------------------------------------------

IMG_SIZE = 112          # smaller for 3D CNN
SEQUENCE_LENGTH = 8     # VERY IMPORTANT
EPOCHS = 5
BATCH_SIZE = 1          # MUST be 1 on CPU

X, y = [], []

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
for label, folder in enumerate(["non_violence", "violence"]):
    folder_path = os.path.join(PROJECT_ROOT, "dataset", folder)
    for file in os.listdir(folder_path):
        video_path = os.path.join(folder_path, file)
        frames = extract_frames(video_path)
        X.append(frames)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("✅ Dataset loaded:", X.shape)

# --------------------------------------------------
# 3D CNN MODEL (NO build_model call)
# --------------------------------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3)),

    tf.keras.layers.Conv3D(16, (3, 3, 3), activation="relu", padding="same"),
    tf.keras.layers.MaxPooling3D((1, 2, 2)),

    tf.keras.layers.Conv3D(32, (3, 3, 3), activation="relu", padding="same"),
    tf.keras.layers.MaxPooling3D((2, 2, 2)),

    tf.keras.layers.GlobalAveragePooling3D(),
    tf.keras.layers.Dense(64, activation="relu"),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------------------------
# Train
# --------------------------------------------------
model.fit(
    X, y,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    shuffle=True
)

# --------------------------------------------------
# Save model
# --------------------------------------------------
models_dir = os.path.join(PROJECT_ROOT, "models")
os.makedirs(models_dir, exist_ok=True)

model.save(os.path.join(models_dir, "obj2_3dcnn.h5"))
print("✅ Objective-2 model saved")
