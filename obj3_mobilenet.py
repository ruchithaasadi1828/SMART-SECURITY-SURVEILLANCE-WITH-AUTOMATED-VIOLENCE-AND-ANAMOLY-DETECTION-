import tensorflow as tf

def build_model():
    base = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights="imagenet",
        input_shape=(224,224,3)
    )
    x = tf.keras.layers.GlobalAveragePooling2D()(base.output)
    out = tf.keras.layers.Dense(1,activation="sigmoid")(x)
    return tf.keras.Model(base.input, out)
