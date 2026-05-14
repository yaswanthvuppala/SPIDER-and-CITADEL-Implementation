import tensorflow as tf
import numpy as np

class CBRSTrainer:
    """Class Balanced Reservoir Sampling (CBRS) Baseline."""
    def __init__(self, model_fn, learning_rate=1e-3, buffer_size=1000, max_epochs=100, patience=3):
        self.model = model_fn()
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.buffer_size = buffer_size
        self.max_epochs = max_epochs
        self.patience = patience
        
        self.buffer_X = []
        self.buffer_y = []

    def train_task(self, task_id, X_labeled, y_labeled, X_unlabeled, X_val, y_val):
        dataset = tf.data.Dataset.from_tensor_slices((X_labeled, y_labeled)).batch(256)
        
        best_val_loss = np.inf
        patience_counter = 0

        for epoch in range(self.max_epochs):
            for X_batch, y_batch in dataset:
                self._train_step(X_batch, y_batch, task_id)

            y_pred_val = self.model(X_val, training=False)
            val_loss = self.loss_fn(y_val, y_pred_val).numpy()
            if val_loss < best_val_loss - 0.01:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break
                    
        self._update_buffer(X_labeled, y_labeled)

    @tf.function
    def _train_step(self, X_batch, y_batch, task_id):
        with tf.GradientTape() as tape:
            y_pred = self.model(X_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred)
            
            if task_id > 0 and len(self.buffer_X) > 0:
                idx = tf.random.shuffle(tf.range(len(self.buffer_X)))[:tf.shape(X_batch)[0]]
                ref_X = tf.gather(self.buffer_X, idx)
                ref_y = tf.gather(self.buffer_y, idx)
                ref_pred = self.model(ref_X, training=True)
                loss += self.loss_fn(ref_y, ref_pred)
                
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

    def _update_buffer(self, X, y):
        # Class balanced selection
        idx_0 = np.where(y == 0)[0]
        idx_1 = np.where(y == 1)[0]
        
        n_samples = min(self.buffer_size // 2, len(idx_0), len(idx_1))
        
        if n_samples > 0:
            sel_0 = np.random.choice(idx_0, n_samples, replace=False)
            sel_1 = np.random.choice(idx_1, n_samples, replace=False)
            
            self.buffer_X.extend(X[sel_0])
            self.buffer_y.extend(y[sel_0])
            self.buffer_X.extend(X[sel_1])
            self.buffer_y.extend(y[sel_1])
            
            # Keep buffer size in check
            if len(self.buffer_X) > self.buffer_size:
                idx = np.random.choice(len(self.buffer_X), self.buffer_size, replace=False)
                self.buffer_X = [self.buffer_X[i] for i in idx]
                self.buffer_y = [self.buffer_y[i] for i in idx]
