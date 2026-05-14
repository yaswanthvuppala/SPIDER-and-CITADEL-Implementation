import tensorflow as tf
import numpy as np

class AGEMTrainer:
    def __init__(self, model_fn, learning_rate=1e-3, buffer_size=1000, max_epochs=100, patience=3):
        self.model = model_fn()
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.buffer_X = None
        self.buffer_y = None
        self.buffer_size = buffer_size
        self.max_epochs = max_epochs
        self.patience = patience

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
        
        grads = tape.gradient(loss, self.model.trainable_variables)
        
        if task_id > 0 and self.buffer_X is not None:
            idx = tf.random.shuffle(tf.range(tf.shape(self.buffer_X)[0]))[:tf.shape(X_batch)[0]]
            ref_X = tf.gather(self.buffer_X, idx)
            ref_y = tf.gather(self.buffer_y, idx)
            
            with tf.GradientTape() as ref_tape:
                ref_pred = self.model(ref_X, training=True)
                ref_loss = self.loss_fn(ref_y, ref_pred)
            ref_grads = ref_tape.gradient(ref_loss, self.model.trainable_variables)
            
            flat_grads = tf.concat([tf.reshape(g, [-1]) for g in grads if g is not None], axis=0)
            flat_ref_grads = tf.concat([tf.reshape(g, [-1]) for g in ref_grads if g is not None], axis=0)
            
            dot = tf.reduce_sum(flat_grads * flat_ref_grads)
            if dot < 0:
                ref_sq = tf.reduce_sum(flat_ref_grads * flat_ref_grads) + 1e-8
                proj = flat_grads - (dot / ref_sq) * flat_ref_grads
                
                idx = 0
                proj_grads = []
                for g in grads:
                    if g is not None:
                        size = tf.size(g)
                        proj_grads.append(tf.reshape(proj[idx:idx+size], tf.shape(g)))
                        idx += size
                    else:
                        proj_grads.append(None)
                grads = proj_grads
                
        self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

    def _update_buffer(self, X, y):
        if self.buffer_X is None:
            idx = np.random.choice(len(X), min(self.buffer_size, len(X)), replace=False)
            self.buffer_X = tf.Variable(X[idx], trainable=False, dtype=tf.float32)
            self.buffer_y = tf.Variable(y[idx], trainable=False, dtype=tf.float32)
        else:
            curr_size = self.buffer_X.shape[0]
            if curr_size < self.buffer_size:
                idx = np.random.choice(len(X), min(self.buffer_size - curr_size, len(X)), replace=False)
                self.buffer_X.assign(tf.concat([self.buffer_X, X[idx]], axis=0))
                self.buffer_y.assign(tf.concat([self.buffer_y, y[idx]], axis=0))
