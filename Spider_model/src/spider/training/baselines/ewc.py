import tensorflow as tf
import numpy as np

class EWCTrainer:
    def __init__(self, model_fn, lambda_ewc=5000, learning_rate=1e-3, max_epochs=100, patience=3):
        self.model = model_fn()
        self.optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
        self.loss_fn = tf.keras.losses.BinaryCrossentropy(from_logits=False)
        self.lambda_ewc = lambda_ewc
        self.max_epochs = max_epochs
        self.patience = patience
        
        self.fisher = []
        self.optpar = []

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

        self._compute_fisher(dataset)

    @tf.function
    def _train_step(self, X_batch, y_batch, task_id):
        with tf.GradientTape() as tape:
            y_pred = self.model(X_batch, training=True)
            loss = self.loss_fn(y_batch, y_pred)
            
            if task_id > 0:
                ewc_loss = 0.0
                for v, f, p in zip(self.model.trainable_variables, self.fisher, self.optpar):
                    ewc_loss += tf.reduce_sum(f * tf.square(v - p))
                loss += (self.lambda_ewc / 2.0) * ewc_loss

        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))

    def _compute_fisher(self, dataset):
        fisher = [tf.zeros_like(v) for v in self.model.trainable_variables]
        num_samples = 0
        
        for X_batch, y_batch in dataset:
            with tf.GradientTape() as tape:
                y_pred = self.model(X_batch, training=True)
                loss = self.loss_fn(y_batch, y_pred)
            grads = tape.gradient(loss, self.model.trainable_variables)
            fisher = [f + tf.square(g) * len(X_batch) for f, g in zip(fisher, grads)]
            num_samples += len(X_batch)
            
        self.fisher = [f / float(num_samples) for f in fisher]
        self.optpar = [tf.identity(v) for v in self.model.trainable_variables]
