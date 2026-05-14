import tensorflow as tf
import numpy as np

class PseudoLabelGenerator:
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        
    def generate(self, model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
        """Generate hard pseudo-labels using previous model."""
        y_prob = model(X, training=False).numpy().squeeze()
        # Handle single sample case
        if y_prob.ndim == 0:
            y_prob = np.expand_dims(y_prob, axis=0)
        y_pseudo = (y_prob > self.threshold).astype(np.float32)
        return y_pseudo
