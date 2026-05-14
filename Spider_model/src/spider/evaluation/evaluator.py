import numpy as np
import tensorflow as tf
from .metrics import compute_metrics

class SPIDEREvaluator:
    def evaluate(self, model: tf.keras.Model, tasks: list) -> dict:
        """Compute ROC-AUC, PR-AUC(A), PR-AUC(B) over all tasks combined."""
        all_y_true, all_y_score = [], []

        for task in tasks:
            for X_batch, y_batch in task["test_ds"]:
                scores = model(X_batch, training=False).numpy().squeeze()
                # Ensure scores is at least 1D
                if scores.ndim == 0:
                    scores = np.expand_dims(scores, axis=0)
                all_y_true.append(y_batch.numpy())
                all_y_score.append(scores)

        y_true  = np.concatenate(all_y_true)
        y_score = np.concatenate(all_y_score)

        return compute_metrics(y_true, y_score)

    def run_experiments(self, model_fn, trainer_cls, tasks, n_seeds=5):
        """Run evaluation across n_seeds task orderings and return mean metrics."""
        all_results = []

        for seed in range(n_seeds):
            tf.random.set_seed(seed)
            np.random.seed(seed)

            # Recreate trainer for each seed to reset state
            # If trainer_cls takes gpm, we need to pass it
            from spider.gpm import GradientProjectionMemory
            
            # Need to initialize depending on whether it's SPIDER or a baseline
            if trainer_cls.__name__ == "SPIDERTrainer":
                gpm = GradientProjectionMemory(threshold=0.97)
                trainer = trainer_cls(model_fn=model_fn, gpm=gpm)
            else:
                trainer = trainer_cls(model_fn=model_fn)

            for task in tasks:
                trainer.train_task(
                    task_id=task["task_id"],
                    X_labeled=task["X_labeled"],
                    y_labeled=task["y_labeled"],
                    X_unlabeled=task["X_unlabeled"],
                    X_val=task["X_val"],
                    y_val=task["y_val"],
                )

            results = self.evaluate(trainer.model, tasks)
            all_results.append(results)
            print(f"Seed {seed}: {results}")

        # Arithmetic mean across seeds (as per paper)
        return {k: float(np.mean([r[k] for r in all_results]))
                for k in all_results[0]}
