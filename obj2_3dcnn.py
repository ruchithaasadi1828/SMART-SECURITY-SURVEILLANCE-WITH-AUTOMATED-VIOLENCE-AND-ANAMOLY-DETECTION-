import tensorflow as tf

def build_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Conv3D(32,(3,3,3),activation='relu',
                               input_shape=(16,224,224,3)),
        tf.keras.layers.MaxPooling3D(),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(64,activation='relu'),
        tf.keras.layers.Dense(1,activation='sigmoid')
    ])
    return model
