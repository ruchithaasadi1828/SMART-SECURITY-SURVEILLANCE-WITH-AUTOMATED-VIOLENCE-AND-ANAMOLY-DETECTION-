import sys
import os
import numpy as np
import tensorflow as tf



from video_utils import extract_frames


X, y = [], []

for f in os.listdir("dataset/violence"):
    X.append(extract_frames(f"dataset/violence/{f}"))
    y.append(1)

for f in os.listdir("dataset/non_violence"):
    X.append(extract_frames(f"dataset/non_violence/{f}"))
    y.append(0)

X, y = np.array(X), np.array(y)

model = build_model()
model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy", tf.keras.metrics.Precision(), tf.keras.metrics.Recall()]
)

model.fit(X, y, epochs=5, batch_size=2)
model.save("models/obj1_model.h5")
