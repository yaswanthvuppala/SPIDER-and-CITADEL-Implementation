import tensorflow as tf
import numpy as np

class GradientProjectionMemory:
    def __init__(self, threshold: float = 0.97):
        self.threshold = threshold   # δ hyperparameter
        self.memory: dict[int, np.ndarray] = {}  # layer_idx → basis matrix

    def update(self, model: tf.keras.Model, dataset: tf.data.Dataset, task_id: int):
        """Build SVD bases from layer activations after task completion."""
        activations = self._collect_activations(model, dataset)

        for layer_idx, R in activations.items():
            # R shape: (hidden_dim, n_samples)
            # TF SVD: R = U @ tf.linalg.diag(S) @ Vh
            S_vals, U, Vh = tf.linalg.svd(R, full_matrices=False)
            S_vals = S_vals.numpy()
            U = U.numpy()

            # Find k: smallest k s.t. sum(S²[:k]) >= δ * sum(S²)
            S_sq = S_vals ** 2
            total = S_sq.sum()
            cumulative = np.cumsum(S_sq)
            k = int(np.searchsorted(cumulative, self.threshold * total)) + 1
            bases = U[:, :k]  # (hidden_dim, k)

            if layer_idx in self.memory:
                # Gram-Schmidt: remove subspace already captured
                M = self.memory[layer_idx]
                proj = M @ (M.T @ bases)
                bases = bases - proj
                # Re-orthogonalize via QR decomposition
                bases, _ = np.linalg.qr(bases)
                self.memory[layer_idx] = np.concatenate([M, bases], axis=1)
            else:
                self.memory[layer_idx] = bases

    def project_gradients(self, gradients: list, model: tf.keras.Model) -> list:
        """Project each variable's gradient orthogonal to stored bases."""
        projected = []
        dense_idx = 0  # index into memory for Dense layers only

        for var, grad in zip(model.trainable_variables, gradients):
            if grad is None:
                projected.append(grad)
                continue
            if "kernel" in var.name and dense_idx in self.memory:
                M = tf.constant(self.memory[dense_idx], dtype=grad.dtype) # (d, k)
                g_shape = tf.shape(grad)
                g_flat = tf.reshape(grad, [g_shape[0], -1]) # (out, in) → flatten
                
                # Projection: ∇' = ∇ - M(Mᵀ∇ᵀ)ᵀ  (operate on input dimension)
                proj = tf.matmul(M, tf.matmul(M, g_flat, transpose_a=True, transpose_b=True))
                g_proj = tf.transpose(tf.transpose(g_flat) - proj)
                
                projected.append(tf.reshape(g_proj, g_shape))
                dense_idx += 1
            else:
                projected.append(grad)
                if "kernel" in var.name:
                    dense_idx += 1

        return projected

    def _collect_activations(self, model: tf.keras.Model,
                              dataset: tf.data.Dataset) -> dict:
        """Build intermediate-output models to extract layer activations."""
        # Identify ReLU layers (Dense layer outputs before activation)
        relu_layers = [l for l in model.layers if "relu" in l.name.lower()
                       or isinstance(l, tf.keras.layers.ReLU)]

        if not relu_layers:
            # Fallback for simple models
            relu_layers = [l for l in model.layers if isinstance(l, tf.keras.layers.Dense) and l.activation.__name__ == 'relu']

        # Build extractor model with all ReLU outputs
        extractor = tf.keras.Model(
            inputs=model.inputs,
            outputs=[l.output for l in relu_layers]
        )

        all_acts = {i: [] for i in range(len(relu_layers))}

        for batch_x, _ in dataset:
            outputs = extractor(batch_x, training=False)
            if not isinstance(outputs, (list, tuple)):
                outputs = [outputs]
            for i, out in enumerate(outputs):
                all_acts[i].append(out.numpy())

        # Stack and transpose: (hidden_dim, n_samples)
        return {
            i: np.concatenate(acts, axis=0).T
            for i, acts in all_acts.items()
        }
