import tensorflow as tf

def dice_loss(y_true, y_pred):
    smooth = 1.0
    y_pred = tf.cast(y_pred, tf.float32)
    y_true = tf.cast(y_true, tf.float32)

    intersection = tf.reduce_sum(y_true * y_pred)
    dice = (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )
    return 1.0 - dice

def dice_coefficient(y_true, y_pred, smooth=1.0):
    y_pred = tf.round(y_pred)
    y_true = tf.cast(y_true, tf.float32)
    intersection = tf.reduce_sum(y_true * y_pred)
    return (2.0 * intersection + smooth) / (
        tf.reduce_sum(y_true) + tf.reduce_sum(y_pred) + smooth
    )

def combined_loss(y_true, y_pred):
    bce = tf.keras.losses.binary_crossentropy(y_true, y_pred)
    dice = dice_loss(y_true, y_pred)
    return 0.5 * bce + 0.5 * dice

def build_unet(input_shape=(256, 256, 1)):
    inputs = tf.keras.Input(shape=input_shape)

    c1 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(inputs)
    c1 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c1)
    p1 = tf.keras.layers.MaxPooling2D((2, 2))(c1)

    c2 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(p1)
    c2 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c2)
    p2 = tf.keras.layers.MaxPooling2D((2, 2))(c2)

    c3 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(p2)
    c3 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(c3)
    p3 = tf.keras.layers.MaxPooling2D((2, 2))(c3)

    c4 = tf.keras.layers.Conv2D(512, (3, 3), activation="relu", padding="same")(p3)
    c4 = tf.keras.layers.Conv2D(512, (3, 3), activation="relu", padding="same")(c4)

    u5 = tf.keras.layers.UpSampling2D((2, 2))(c4)
    u5 = tf.keras.layers.concatenate([u5, c3])
    c5 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(u5)
    c5 = tf.keras.layers.Conv2D(256, (3, 3), activation="relu", padding="same")(c5)

    u6 = tf.keras.layers.UpSampling2D((2, 2))(c5)
    u6 = tf.keras.layers.concatenate([u6, c2])
    c6 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(u6)
    c6 = tf.keras.layers.Conv2D(128, (3, 3), activation="relu", padding="same")(c6)

    u7 = tf.keras.layers.UpSampling2D((2, 2))(c6)
    u7 = tf.keras.layers.concatenate([u7, c1])
    c7 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(u7)
    c7 = tf.keras.layers.Conv2D(64, (3, 3), activation="relu", padding="same")(c7)

    outputs = tf.keras.layers.Conv2D(1, (1, 1), activation="sigmoid")(c7)

    model = tf.keras.Model(inputs=[inputs], outputs=[outputs])
    return model

def create_compiled_model(input_shape=(256, 256, 1)):
    model = build_unet(input_shape)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=combined_loss,
        metrics=[dice_coefficient, tf.keras.metrics.BinaryAccuracy()]
    )

    return model
