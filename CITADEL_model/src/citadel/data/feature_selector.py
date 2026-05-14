"""
CITADEL PCA-based Feature Selector
===================================
Unsupervised dimensionality reduction using PCA loading magnitudes.
Selects top-k features explaining the most variance without attack labels.
"""

import numpy as np
from sklearn.decomposition import PCA


class PCAFeatureSelector:
    """Select top-k features using PCA loading magnitude ranking.

    The approach:
    1. Fit PCA on benign-only data
    2. Find M = minimum PCs for `variance_threshold` explained variance
    3. Rank features by cumulative absolute loading: R(x_i) = Σ_{j=1}^{M} |a_{j,i}|
    4. Select top-k features

    Parameters
    ----------
    variance_threshold : float
        Cumulative explained variance threshold (default: 0.95).
    top_k : int
        Number of features to select (default: 31).
    """

    def __init__(self, variance_threshold: float = 0.95, top_k: int = 31):
        self.variance_threshold = variance_threshold
        self.top_k = top_k
        self.selected_features_ = None
        self.selected_indices_ = None
        self.pca_ = None
        self.feature_scores_ = None
        self.M_ = None

    def fit(self, X_benign: np.ndarray, feature_names: list):
        """Fit PCA on benign data and rank features.

        Parameters
        ----------
        X_benign : np.ndarray
            Benign-only normalized feature matrix (N_benign, d).
        feature_names : list[str]
            Feature column names.

        Returns
        -------
        self
        """
        self.pca_ = PCA()
        self.pca_.fit(X_benign)

        # Find M: minimum PCs for variance_threshold
        cumvar = np.cumsum(self.pca_.explained_variance_ratio_)
        self.M_ = int(np.searchsorted(cumvar, self.variance_threshold) + 1)

        # Loading magnitudes across top-M components
        loadings = np.abs(self.pca_.components_[:self.M_])  # (M, d)
        scores = loadings.sum(axis=0)  # R(x_i) per feature

        self.feature_scores_ = scores

        # Rank and select top-k
        ranked_idx = np.argsort(scores)[::-1]
        actual_k = min(self.top_k, len(feature_names))

        self.selected_indices_ = ranked_idx[:actual_k]
        self.selected_features_ = [feature_names[i]
                                   for i in self.selected_indices_]

        print(f"  [FeatureSelector] PCA components for {self.variance_threshold*100:.0f}% "
              f"variance: M={self.M_}")
        print(f"  [FeatureSelector] Selected {actual_k} features from "
              f"{len(feature_names)} total")

        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Reduce X to the selected features.

        Parameters
        ----------
        X : np.ndarray
            Full feature matrix (N, d).

        Returns
        -------
        X_filtered : np.ndarray
            Filtered feature matrix (N, top_k).
        """
        if self.selected_indices_ is None:
            raise RuntimeError("Must call fit() before transform()")
        return X[:, self.selected_indices_]

    def fit_transform(self, X_benign: np.ndarray,
                      feature_names: list) -> np.ndarray:
        """Fit on benign data and transform the same data."""
        self.fit(X_benign, feature_names)
        return self.transform(X_benign)
