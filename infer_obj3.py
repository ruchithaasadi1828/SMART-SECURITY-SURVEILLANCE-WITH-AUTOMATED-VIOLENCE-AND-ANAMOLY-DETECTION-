import tensorflow as tf, numpy as np
from video_utils import extract_frames

model = tf.keras.models.load_model("models/obj3_efficientnet.h5")

def predict(video):
    frames = extract_frames(video)
    frame = np.mean(frames, axis=0)
    return model.predict(np.expand_dims(frame, axis=0))[0][0]
