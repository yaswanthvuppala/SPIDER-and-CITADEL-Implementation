"""
CITADEL Novelty Detector
=========================
Local Outlier Factor (LOF) wrapper for anomaly scoring in
the MAE latent space. Trained on benign representations only.
"""

import numpy as np
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    average_precision_score, precision_recall_curve,
)


class LOFNoveltyDetector:
    """LOF-based novelty detector for anomaly detection.

    Trains on benign latent features and detects attacks as outliers
    using local density estimation.

    Parameters
    ----------
    n_neighbors : int
        Number of neighbors for LOF (default: 20).
    contamination : float
        Expected proportion of outliers (default: 0.1).
    """

    def __init__(self, n_neighbors: int = 20,
                 contamination: float = 0.1):
        self.n_neighbors = n_neighbors
        self.contamination = contamination
        self.clf = None
        self._build()

    def _build(self):
        """Create a fresh LOF instance."""
        self.clf = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True,  # Required for predict() on new data
        )

    def fit(self, Z_benign: np.ndarray):
        """Fit LOF on benign latent features.

        Parameters
        ----------
        Z_benign : np.ndarray
            Benign latent representations (N_benign, latent_dim).

        Returns
        -------
        self
        """
        # Rebuild to avoid refit errors
        self._build()
        actual_neighbors = min(self.n_neighbors, len(Z_benign) - 1)
        if actual_neighbors < self.n_neighbors:
            self.clf.n_neighbors = max(1, actual_neighbors)
        self.clf.fit(Z_benign)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Predict anomalies.

        Parameters
        ----------
        Z : np.ndarray
            Latent representations (N, latent_dim).

        Returns
        -------
        y_pred : np.ndarray
            Binary predictions: 0=benign, 1=attack.
        """
        # LOF returns +1 for inliers, -1 for outliers
        raw = self.clf.predict(Z)
        return (raw == -1).astype(int)

    def score_samples(self, Z: np.ndarray) -> np.ndarray:
        """Get anomaly scores (higher = more anomalous).

        Parameters
        ----------
        Z : np.ndarray
            Latent representations (N, latent_dim).

        Returns
        -------
        scores : np.ndarray
            Anomaly scores (negated LOF scores so higher = more anomalous).
        """
        return -self.clf.score_samples(Z)

    def evaluate(self, Z_test: np.ndarray,
                 y_true: np.ndarray) -> dict:
        """Evaluate detection performance.

        Parameters
        ----------
        Z_test : np.ndarray
            Test latent representations.
        y_true : np.ndarray
            True binary labels (0=benign, 1=attack).

        Returns
        -------
        metrics : dict
            Dictionary with precision, recall, F1, and PR-AUC.
        """
        y_pred = self.predict(Z_test)
        scores = self.score_samples(Z_test)

        metrics = {
            "precision": float(precision_score(y_true, y_pred,
                                               zero_division=0)),
            "recall": float(recall_score(y_true, y_pred,
                                         zero_division=0)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        }

        # PR-AUC (handle edge cases)
        try:
            metrics["pr_auc"] = float(
                average_precision_score(y_true, scores))
        except ValueError:
            metrics["pr_auc"] = 0.0

        return metrics
