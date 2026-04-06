import tensorflow as tf, numpy as np
from video_utils import extract_frames

model = tf.keras.models.load_model("Models/obj2_3dcnn.h5")

def predict(video):
    frames = extract_frames(video)
    frames = np.expand_dims(frames, axis=0)
    return model.predict(frames)[0][0]
