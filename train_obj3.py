import os
import sys
import numpy as np
import tensorflow as tf

# --------------------------------------------------
# Fix Python path
# --------------------------------------------------
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from video_utils import extract_frames
# --------------------------------------------------

IMG_SIZE = 224
SEQUENCE_LENGTH = 16
EPOCHS = 5
BATCH_SIZE = 2

X, y = [], []

# --------------------------------------------------
# Load dataset
# --------------------------------------------------
for label, folder in enumerate(["non_violence", "violence"]):
    folder_path = os.path.join(PROJECT_ROOT, "dataset", folder)

    for file in os.listdir(folder_path):
        video_path = os.path.join(folder_path, file)

        frames = extract_frames(video_path)

        # Average frames -> single image
        avg_frame = np.mean(frames, axis=0)

        X.append(avg_frame)
        y.append(label)

X = np.array(X)
y = np.array(y)

print("✅ Dataset loaded:", X.shape, y.shape)

# --------------------------------------------------
# EfficientNetB0 MODEL (DIFFERENT FROM Obj-1)
# --------------------------------------------------
base_model = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

base_model.trainable = False

model = tf.keras.Sequential([
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(128, activation="relu"),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=[
        "accuracy",
        tf.keras.metrics.Precision(name="precision"),
        tf.keras.metrics.Recall(name="recall")
    ]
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

model.save(os.path.join(models_dir, "obj3_efficientnet.h5"))
print("✅ Objective-3 EfficientNet model saved")
