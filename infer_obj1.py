import tensorflow as tf, numpy as np
from video_utils import extract_frames

model = tf.keras.models.load_model("Models/obj1_model.h5")

def predict(video):
    frames = extract_frames(video)
    frames = np.expand_dims(frames, axis=0)
    score = model.predict(frames)[0][0]
    return score
