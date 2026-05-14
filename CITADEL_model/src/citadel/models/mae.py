"""
CITADEL Masked Autoencoder (MAE)
=================================
Convolutional encoder-decoder trained with self-supervised masked
reconstruction on benign grayscale image patches.

Architecture:
  Encoder: Conv2D(16) → Conv2D(32) → Flatten → Dense(128) → Dense(latent_dim)
  Decoder: Dense(128) → Dense(32*H*W) → Reshape → Conv2D(16) → Conv2D(1, sigmoid)

Training:
  - 75% random pixel masking
  - MSE loss computed ONLY on masked pixels
  - Adam optimizer
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


# ── Encoder ─────────────────────────────────────────────────
def build_encoder(img_size: int = 8, latent_dim: int = 64) -> keras.Model:
    """Build the convolutional encoder.

    Parameters
    ----------
    img_size : int
        Input image side length.
    latent_dim : int
        Dimensionality of the bottleneck representation.

    Returns
    -------
    keras.Model
        Encoder model: (B, H, W, 1) → (B, latent_dim)
    """
    inp = keras.Input(shape=(img_size, img_size, 1))
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(inp)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    z = layers.Dense(latent_dim, name="latent")(x)  # Bottleneck
    return keras.Model(inp, z, name="encoder")


# ── Decoder ─────────────────────────────────────────────────
def build_decoder(img_size: int = 8, latent_dim: int = 64) -> keras.Model:
    """Build the convolutional decoder.

    Parameters
    ----------
    img_size : int
        Output image side length.
    latent_dim : int
        Dimensionality of the input latent vector.

    Returns
    -------
    keras.Model
        Decoder model: (B, latent_dim) → (B, H, W, 1)
    """
    inp = keras.Input(shape=(latent_dim,))
    x = layers.Dense(128, activation="relu")(inp)
    x = layers.Dense(32 * img_size * img_size, activation="relu")(x)
    x = layers.Reshape((img_size, img_size, 32))(x)
    x = layers.Conv2D(16, 3, padding="same", activation="relu")(x)
    out = layers.Conv2D(1, 3, padding="same", activation="sigmoid")(x)
    return keras.Model(inp, out, name="decoder")


# ── Masked Autoencoder ───────────────────────────────────────
class MaskedAutoencoder(keras.Model):
    """Masked Autoencoder for self-supervised representation learning.

    Randomly masks `mask_ratio` fraction of input pixels and trains
    the encoder-decoder to reconstruct only the masked positions.

    Parameters
    ----------
    img_size : int
        Input/output image side length.
    latent_dim : int
        Bottleneck dimensionality.
    mask_ratio : float
        Fraction of pixels to mask (default: 0.75).
    """

    def __init__(self, img_size: int = 8, latent_dim: int = 64,
                 mask_ratio: float = 0.75, **kwargs):
        super().__init__(**kwargs)
        self.img_size = img_size
        self.latent_dim = latent_dim
        self.mask_ratio = mask_ratio
        self.encoder = build_encoder(img_size, latent_dim)
        self.decoder = build_decoder(img_size, latent_dim)

    def generate_mask(self, batch_size: int) -> np.ndarray:
        """Generate random binary masks.

        Parameters
        ----------
        batch_size : int
            Number of masks to generate.

        Returns
        -------
        masks : np.ndarray
            Binary masks of shape (B, H, W, 1). 1 = masked pixel.
        """
        total = self.img_size * self.img_size
        num_mask = int(total * self.mask_ratio)
        masks = np.zeros((batch_size, self.img_size, self.img_size, 1),
                         dtype=np.float32)
        for b in range(batch_size):
            idx = np.random.permutation(total)[:num_mask]
            rows = idx // self.img_size
            cols = idx % self.img_size
            masks[b, rows, cols, 0] = 1.0
        return masks

    def _generate_mask_tf(self, batch_size_tensor):
        """Generate masks compatible with TF graph mode via tf.numpy_function."""
        def _np_mask(batch_size):
            return self.generate_mask(int(batch_size))

        mask = tf.numpy_function(
            _np_mask, [batch_size_tensor], tf.float32)
        mask.set_shape([None, self.img_size, self.img_size, 1])
        return mask

    def call(self, x, training=False):
        """Forward pass with masking.

        Parameters
        ----------
        x : tf.Tensor
            Input images (B, H, W, 1) normalized to [0, 1].
        training : bool
            Whether in training mode.

        Returns
        -------
        loss : tf.Tensor
            MSE loss on masked pixels only.
        z : tf.Tensor
            Latent representations (B, latent_dim).
        x_recon : tf.Tensor
            Reconstructed images (B, H, W, 1).
        """
        B = tf.shape(x)[0]
        mask = self._generate_mask_tf(B)

        # Apply mask: zero out masked pixels
        x_masked = x * (1.0 - mask)

        # Encode and decode
        z = self.encoder(x_masked, training=training)
        x_recon = self.decoder(z, training=training)

        # MSE only on masked pixels
        loss = tf.reduce_sum((x_recon - x) ** 2 * mask) / (
            tf.reduce_sum(mask) + 1e-8
        )

        return loss, z, x_recon

    def train_step(self, data):
        """Custom training step.

        Parameters
        ----------
        data : tuple
            Tuple containing (x,) — the input images.

        Returns
        -------
        dict
            Metrics dictionary with 'masked_mse' loss.
        """
        (x,) = data
        with tf.GradientTape() as tape:
            loss, _, _ = self(x, training=True)
        grads = tape.gradient(loss, self.trainable_variables)
        self.optimizer.apply_gradients(
            zip(grads, self.trainable_variables))
        return {"masked_mse": loss}

    def get_config(self):
        config = super().get_config()
        config.update({
            "img_size": self.img_size,
            "latent_dim": self.latent_dim,
            "mask_ratio": self.mask_ratio,
        })
        return config


# ── Training helper ──────────────────────────────────────────
def train_mae(mae: MaskedAutoencoder, X_img: np.ndarray,
              epochs: int = 20, batch_size: int = 64,
              lr: float = 1e-3, verbose: int = 0) -> list:
    """Train the MAE on grayscale images.

    Parameters
    ----------
    mae : MaskedAutoencoder
        Model to train.
    X_img : np.ndarray
        Grayscale images (N, H, W) with values in [0, 255].
    epochs : int
        Number of training epochs.
    batch_size : int
        Training batch size.
    lr : float
        Learning rate for Adam optimizer.
    verbose : int
        Keras verbosity level.

    Returns
    -------
    history_losses : list[float]
        Per-epoch average loss values.
    """
    # (N, H, W) → (N, H, W, 1) normalized to [0, 1]
    X = X_img[..., np.newaxis].astype(np.float32) / 255.0

    ds = (tf.data.Dataset.from_tensor_slices((X,))
          .shuffle(len(X))
          .batch(batch_size)
          .prefetch(tf.data.AUTOTUNE))

    mae.compile(optimizer=keras.optimizers.Adam(learning_rate=lr))
    history = mae.fit(ds, epochs=epochs, verbose=verbose)

    return history.history.get("masked_mse", [])


def extract_latent(mae: MaskedAutoencoder,
                   X_img: np.ndarray) -> np.ndarray:
    """Extract latent representations from images.

    Parameters
    ----------
    mae : MaskedAutoencoder
        Trained MAE model.
    X_img : np.ndarray
        Grayscale images (N, H, W) with values in [0, 255].

    Returns
    -------
    Z : np.ndarray
        Latent representations (N, latent_dim).
    """
    X = X_img[..., np.newaxis].astype(np.float32) / 255.0
    return mae.encoder.predict(X, verbose=0)
