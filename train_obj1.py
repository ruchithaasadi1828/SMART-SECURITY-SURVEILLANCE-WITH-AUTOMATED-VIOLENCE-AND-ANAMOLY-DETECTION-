import os
import sys
import numpy as np
import tensorflow as tf

# --------------------------------------------------
# Add project root to Python path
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
# Load Violence Videos
# --------------------------------------------------
violence_dir = os.path.join(PROJECT_ROOT, "dataset", "violence")
for file in os.listdir(violence_dir):
    path = os.path.join(violence_dir, file)
    frames = extract_frames(path)
    X.append(frames)
    y.append(1)

# --------------------------------------------------
# Load Non-Violence Videos
# --------------------------------------------------
non_violence_dir = os.path.join(PROJECT_ROOT, "dataset", "non_violence")
for file in os.listdir(non_violence_dir):
    path = os.path.join(non_violence_dir, file)
    frames = extract_frames(path)
    X.append(frames)
    y.append(0)

X = np.array(X)
y = np.array(y)

print("✅ Dataset loaded:", X.shape, y.shape)

# --------------------------------------------------
# Model definition (NO build_model function)
# --------------------------------------------------
base_model = tf.keras.applications.MobileNetV2(
    include_top=False,
    weights="imagenet",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base_model.trainable = False

model = tf.keras.Sequential([
    tf.keras.layers.TimeDistributed(
        base_model,
        input_shape=(SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3)
    ),
    tf.keras.layers.TimeDistributed(
        tf.keras.layers.GlobalAveragePooling2D()
    ),
    tf.keras.layers.LSTM(64),
    tf.keras.layers.Dense(1, activation="sigmoid")
])

model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# --------------------------------------------------
# Training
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

model_path = os.path.join(models_dir, "obj1_model.h5")
model.save(model_path)

print(f"✅ Model saved successfully at: {model_path}")
