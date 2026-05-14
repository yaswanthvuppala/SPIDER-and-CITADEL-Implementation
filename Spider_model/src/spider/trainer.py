import tensorflow as tf
import numpy as np
from .buffer import UnlabeledBufferMemory
from .pseudo_labeler import PseudoLabelGenerator

class SPIDERTrainer:
    def __init__(self, model_fn, gpm, learning_rate=1e-3,
                 buffer_size=1000, labeled_ratio=0.20,
                 max_epochs=100, patience=3):
        self.model = model_fn()          # callable that returns tf.keras.Model
        self.gpm = gpm
        self.optimizer = tf.keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=0.9,
            nesterov=True
        )
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.buffer = UnlabeledBufferMemory(buffer_size)
        self.pseudo_labeler = PseudoLabelGenerator(threshold=0.5)
        
        self.labeled_ratio = labeled_ratio
        self.max_epochs = max_epochs
        self.patience = patience
        self.prev_model = None

    def train_task(self, task_id: int,
                   X_labeled: np.ndarray, y_labeled: np.ndarray,
                   X_unlabeled: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray):

        lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
            self.optimizer.learning_rate, decay_steps=1, decay_rate=0.96
        )
        best_val_loss = np.inf
        patience_counter = 0

        for epoch in range(self.max_epochs):
            dataset = self._make_combined_dataset(
                X_labeled, y_labeled, X_unlabeled, task_id
            )

            for X_batch, y_batch in dataset:
                self._train_step(X_batch, y_batch, task_id)

            # Validation & early stopping
            y_pred_val = self.model(X_val, training=False)
            val_loss = self.loss_fn(y_val, y_pred_val).numpy()

            if val_loss < best_val_loss - 0.01:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print(f"  Early stop at epoch {epoch+1}")
                    break

        # Post-task: update GPM with this task's activations
        if task_id > 0:
            gpm_ds = tf.data.Dataset.from_tensor_slices(
                (X_labeled, y_labeled)
            ).batch(256)
            self.gpm.update(self.model, gpm_ds, task_id)

        # Save snapshot of model for next task's pseudo-labeling (deep copy weights)
        self.prev_model = tf.keras.models.clone_model(self.model)
        self.prev_model.set_weights(self.model.get_weights())

        # Replace buffer with unlabeled samples — NO labels stored (privacy)
        self.buffer.update(X_unlabeled)

    @tf.function
    def _train_step(self, X_batch, y_batch, task_id):
        with tf.GradientTape() as tape:
            y_pred = self.model(X_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred)

        gradients = tape.gradient(loss, self.model.trainable_variables)

        # Core SPIDER step: project gradients ⊥ GPM for tasks > 0
        if task_id > 0:
            gradients = self.gpm.project_gradients(gradients, self.model)

        self.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )

    def _make_combined_dataset(self, X_l, y_l, X_u, task_id):
        """Combine labeled, pseudo-labeled unlabeled, and pseudo-labeled buffer."""
        datasets = []

        # Labeled data
        ds_labeled = tf.data.Dataset.from_tensor_slices(
            (X_l.astype(np.float32), y_l.astype(np.float32))
        )
        datasets.append(ds_labeled)

        if task_id > 0 and self.prev_model is not None:
            # Pseudo-label current task's unlabeled data with f^(t-1)
            if len(X_u) > 0:
                y_u_pseudo = self.pseudo_labeler.generate(self.prev_model, X_u)
                ds_unlabeled = tf.data.Dataset.from_tensor_slices(
                    (X_u.astype(np.float32), y_u_pseudo)
                )
                datasets.append(ds_unlabeled)

            # Pseudo-label buffer memory (unlabeled only)
            buffer_data = self.buffer.get_data()
            if buffer_data is not None and len(buffer_data) > 0:
                y_m_pseudo = self.pseudo_labeler.generate(self.prev_model, buffer_data)
                ds_buffer = tf.data.Dataset.from_tensor_slices(
                    (buffer_data.astype(np.float32), y_m_pseudo)
                )
                datasets.append(ds_buffer)

        # Concatenate all sources and shuffle
        combined = datasets[0]
        for ds in datasets[1:]:
            combined = combined.concatenate(ds)

        return (combined
                .shuffle(buffer_size=10_000)
                .batch(256)
                .prefetch(tf.data.AUTOTUNE))
