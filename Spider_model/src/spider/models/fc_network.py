import tensorflow as tf

def build_fc_model(input_dim: int, hidden_units: list[int]) -> tf.keras.Model:
    """Build a fully-connected binary classifier (NID backbone)."""
    model = tf.keras.Sequential(name="FC_NID")
    model.add(tf.keras.layers.InputLayer(input_shape=(input_dim,)))
    for units in hidden_units:
        model.add(tf.keras.layers.Dense(units))
        model.add(tf.keras.layers.ReLU())
        model.add(tf.keras.layers.BatchNormalization())
    model.add(tf.keras.layers.Dense(1, activation="sigmoid"))
    return model
