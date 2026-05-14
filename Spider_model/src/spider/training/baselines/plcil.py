import tensorflow as tf
import numpy as np

class PLCILTrainer:
    """PseudoLabel Class Incremental CL (PLCIL) Baseline."""
    def __init__(self, model_fn, learning_rate=1e-3, max_epochs=100, patience=3):
        self.model = model_fn()
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.max_epochs = max_epochs
        self.patience = patience
        self.prev_model = None

    def train_task(self, task_id, X_labeled, y_labeled, X_unlabeled, X_val, y_val):
        datasets = [tf.data.Dataset.from_tensor_slices((X_labeled.astype(np.float32), y_labeled.astype(np.float32)))]
        
        if task_id > 0 and self.prev_model is not None and len(X_unlabeled) > 0:
            y_u_prob = self.prev_model(X_unlabeled, training=False).numpy().squeeze()
            if y_u_prob.ndim == 0:
                y_u_prob = np.expand_dims(y_u_prob, axis=0)
            y_u_pseudo = (y_u_prob > 0.5).astype(np.float32)
            datasets.append(tf.data.Dataset.from_tensor_slices((X_unlabeled.astype(np.float32), y_u_pseudo)))
            
        combined = datasets[0]
        for ds in datasets[1:]:
            combined = combined.concatenate(ds)
            
        dataset = combined.shuffle(10000).batch(256)
        
        best_val_loss = np.inf
        patience_counter = 0

        for epoch in range(self.max_epochs):
            for X_batch, y_batch in dataset:
                self._train_step(X_batch, y_batch)

            y_pred_val = self.model(X_val, training=False)
            val_loss = self.loss_fn(y_val, y_pred_val).numpy()
            if val_loss < best_val_loss - 0.01:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break
                    
        self.prev_model = tf.keras.models.clone_model(self.model)
        self.prev_model.set_weights(self.model.get_weights())

    @tf.function
    def _train_step(self, X_batch, y_batch):
        with tf.GradientTape() as tape:
            y_pred = self.model(X_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred)
                
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
