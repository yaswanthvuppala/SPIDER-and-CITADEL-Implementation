"""
CITADEL Training Pipeline
===========================
Orchestrates the full continual learning lifecycle:
  Task loop → drift detection → memory update → MAE training →
  LOF fitting → evaluation across all seen tasks.
"""

import os
import json
import time
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import average_precision_score

from citadel.models.mae import train_mae, extract_latent


class CITADELPipeline:
    """Full CITADEL continual learning pipeline.

    Parameters
    ----------
    mae : MaskedAutoencoder
    detector : LOFNoveltyDetector
    memory_mgr : MemoryManager
    hier_mem : HierarchicalMemory
    img_mapper : TabularToImageMapper
    feature_sel : PCAFeatureSelector
    n_tasks : int — Number of CL tasks.
    config : dict — Full configuration dictionary.
    """

    def __init__(self, mae, detector, memory_mgr, hier_mem,
                 img_mapper, feature_sel, n_tasks=5, config=None):
        self.mae = mae
        self.detector = detector
        self.mem_mgr = memory_mgr
        self.hier = hier_mem
        self.img_mapper = img_mapper
        self.feat_sel = feature_sel
        self.c = n_tasks
        self.config = config or {}
        self.R = np.zeros((n_tasks, n_tasks))
        self.task_losses = []  # Per-task training loss curves

    def run(self, tasks, output_dir="outputs"):
        """Execute the continual learning pipeline.

        Parameters
        ----------
        tasks : list
            From ConceptCreator: list of
            (benign_idx, attack_idx, X_benign, X_attack) per task.
        output_dir : str
            Base output directory.

        Returns
        -------
        R : np.ndarray — Result matrix.
        metrics_log : list — Per-task metrics dicts.
        """
        output_cfg = self.config.get("output", {})
        base_dir = Path(output_dir)
        ckpt_dir = Path(output_cfg.get("checkpoints_dir", base_dir / "checkpoints"))
        results_dir = Path(output_cfg.get("results_dir", base_dir / "reports"))
        os.makedirs(ckpt_dir, exist_ok=True)
        os.makedirs(results_dir, exist_ok=True)

        # Build per-task test sets (using 30% of each task's data)
        task_tests = []
        task_trains = []
        for i, (b_idx, a_idx, X_b, X_a) in enumerate(tasks):
            # Use 70% benign for training, 30% + attacks for testing
            n_train = int(len(X_b) * 0.7)
            X_b_train = X_b[:n_train]
            X_b_test = X_b[n_train:]

            # Test set: benign test + attack samples
            n_test_attack = min(len(X_a), len(X_b_test) * 2)
            X_test = np.vstack([X_b_test, X_a[:n_test_attack]])
            y_test = np.concatenate([
                np.zeros(len(X_b_test)),
                np.ones(n_test_attack),
            ])

            task_trains.append(X_b_train)
            task_tests.append((X_test, y_test))

        metrics_log = []

        for i in range(self.c):
            t0 = time.time()
            print(f"\n{'='*60}")
            print(f"  TASK {i+1}/{self.c}")
            print(f"{'='*60}")

            X_train = task_trains[i]

            # 1) Drift detection & memory update
            drifted, severity = self.mem_mgr.detect_drift(X_train)
            print(f"  Drift: {drifted}, severity: {severity:.4f}")

            if drifted:
                buf = self.mem_mgr.buffer
                if buf is not None and buf.ndim == 2 and len(buf) > 0:
                    M_temp = self.mem_mgr.strategic_forget(buf, X_train)
                    M_temp = self.mem_mgr.strategic_sample(M_temp, X_train)
                else:
                    M_temp = X_train[:self.mem_mgr.capacity]
                self.hier.update(M_temp, severity)
                self.mem_mgr.buffer = self.hier.buffer

            # 2) Convert benign buffer → images → train MAE
            buf = self.mem_mgr.buffer
            if buf is None or buf.ndim != 2 or len(buf) == 0:
                buf = X_train[:self.mem_mgr.capacity]
                self.mem_mgr.buffer = buf

            print(f"  Buffer size: {len(buf)}")
            X_img = self.img_mapper.transform(buf)

            mae_cfg = self.config.get("mae", {})
            losses = train_mae(
                self.mae, X_img,
                epochs=mae_cfg.get("epochs", 20),
                batch_size=mae_cfg.get("batch_size", 64),
                lr=mae_cfg.get("learning_rate", 1e-3),
                verbose=0,
            )
            self.task_losses.append(losses)
            print(f"  MAE final loss: {losses[-1]:.6f}" if losses else "  MAE: no loss")

            # Save checkpoint
            ckpt_path = ckpt_dir / f"encoder_task{i}.weights.h5"
            self.mae.encoder.save_weights(ckpt_path)

            # 3) Refit LOF on latent benign features
            Z_train = extract_latent(self.mae, X_img)
            self.detector.fit(Z_train)
            print(f"  LOF fitted on {len(Z_train)} latent vectors")

            # 4) Evaluate on all seen tasks
            task_metrics = {}
            for j in range(i + 1):
                X_test, y_test = task_tests[j]
                X_test_img = self.img_mapper.transform(X_test)
                Z_test = extract_latent(self.mae, X_test_img)

                try:
                    scores = self.detector.score_samples(Z_test)
                    pr_auc = average_precision_score(y_test, scores)
                except Exception:
                    pr_auc = 0.0

                self.R[i, j] = pr_auc
                task_metrics[f"task_{j}"] = round(pr_auc, 4)

            elapsed = time.time() - t0
            print(f"  PR-AUC row: {[round(self.R[i,j], 4) for j in range(i+1)]}")
            print(f"  Time: {elapsed:.1f}s")

            metrics_log.append({
                "task": i,
                "pr_auc": task_metrics,
                "buffer_size": len(self.mem_mgr.buffer) if self.mem_mgr.buffer is not None else 0,
                "drift_severity": severity,
                "mae_final_loss": float(losses[-1]) if losses else None,
                "elapsed_seconds": round(elapsed, 1),
            })

        # Save results
        results = {
            "result_matrix": self.R.tolist(),
            "task_log": metrics_log,
        }
        with open(results_dir / "results.json", "w") as f:
            json.dump(results, f, indent=2)

        return self.R, metrics_log
