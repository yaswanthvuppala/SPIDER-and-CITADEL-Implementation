import tensorflow as tf

def build_alexnet_binary(input_shape=(32, 32, 3)) -> tf.keras.Model:
    """AlexNet-style backbone + binary head for CIFAR datasets."""
    base = tf.keras.Sequential([
        tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same", input_shape=input_shape),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
        tf.keras.layers.MaxPooling2D(2),
        tf.keras.layers.Conv2D(256, 3, activation="relu", padding="same"),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(100, activation="relu"),
        tf.keras.layers.Dense(50, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ], name="AlexNet_Binary")
    return base
