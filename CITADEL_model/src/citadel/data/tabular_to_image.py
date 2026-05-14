"""
CITADEL Tabular-to-Image Mapper
================================
DeepInsight-style conversion of tabular feature vectors into
grayscale image matrices using t-SNE for spatial layout.

Each feature is assigned a unique pixel position in an (img_size × img_size)
grid via the Hungarian algorithm to enforce bijection.
"""

import numpy as np
from sklearn.manifold import TSNE
from scipy.optimize import linear_sum_assignment


class TabularToImageMapper:
    """Convert tabular feature vectors to grayscale images.

    Steps:
    1. Fit t-SNE on transposed benign features to get 2D coords per feature
    2. Normalize coords to [0, img_size-1] grid
    3. Resolve collisions via Hungarian algorithm (linear sum assignment)
    4. Map each sample's feature values to pixel intensities [0, 255]

    Parameters
    ----------
    img_size : int
        Side length of the square output image (default: 8).
    """

    def __init__(self, img_size: int = 8):
        self.img_size = img_size
        self.feature_coords_ = None  # list of (row, col) per feature

    def fit(self, X_benign: np.ndarray):
        """Compute spatial feature layout from benign data.

        Parameters
        ----------
        X_benign : np.ndarray
            Benign-only filtered feature matrix (N, k) where k ≤ img_size².

        Returns
        -------
        self
        """
        k = X_benign.shape[1]
        assert k <= self.img_size ** 2, (
            f"Number of features ({k}) exceeds grid capacity "
            f"({self.img_size}×{self.img_size}={self.img_size**2})"
        )

        # t-SNE on transposed data: (k, N) → (k, 2)
        perplexity = min(30, max(2, k - 1))  # Must be < k
        tsne = TSNE(n_components=2, random_state=42,
                    perplexity=perplexity)
        coords_2d = tsne.fit_transform(X_benign.T)  # (k, 2)

        # Normalize to [0, img_size-1]
        mn = coords_2d.min(axis=0)
        mx = coords_2d.max(axis=0)
        norm = (coords_2d - mn) / (mx - mn + 1e-8)
        grid = (norm * (self.img_size - 1)).astype(int)
        grid = np.clip(grid, 0, self.img_size - 1)

        # Resolve collisions via Hungarian algorithm
        self.feature_coords_ = self._resolve_collisions(grid, k)

        print(f"  [ImageMapper] Mapped {k} features to "
              f"{self.img_size}×{self.img_size} grid")
        return self

    def _resolve_collisions(self, grid: np.ndarray, k: int) -> list:
        """Use Hungarian algorithm to ensure each feature → unique pixel.

        Parameters
        ----------
        grid : np.ndarray
            Initial (k, 2) grid coordinates.
        k : int
            Number of features.

        Returns
        -------
        list of (row, col) tuples, one per feature.
        """
        total_cells = self.img_size ** 2
        cells = [(r, c) for r in range(self.img_size)
                 for c in range(self.img_size)]

        # Build cost matrix: distance from each feature's initial position
        # to each possible grid cell
        cost = np.zeros((k, total_cells))
        for i, (gr, gc) in enumerate(grid):
            for j, (cr, cc) in enumerate(cells):
                cost[i, j] = (gr - cr) ** 2 + (gc - cc) ** 2

        # Solve assignment
        row_ind, col_ind = linear_sum_assignment(cost)
        return [cells[j] for j in col_ind]

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transform tabular data to grayscale images.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix (N, k).

        Returns
        -------
        images : np.ndarray
            Grayscale images (N, img_size, img_size) with values in [0, 255].
        """
        if self.feature_coords_ is None:
            raise RuntimeError("Must call fit() before transform()")

        N, k = X.shape
        imgs = np.zeros((N, self.img_size, self.img_size), dtype=np.float32)

        # Per-sample normalization to [0, 255]
        # Use global min/max to avoid issues with single-sample transforms
        x_min = X.min(axis=0, keepdims=True)
        x_max = X.max(axis=0, keepdims=True)
        denom = x_max - x_min + 1e-8
        X_norm = (X - x_min) / denom
        X_pix = (X_norm * 255.0).astype(np.float32)

        for i in range(N):
            for feat_j, (r, c) in enumerate(self.feature_coords_):
                if feat_j < k:
                    imgs[i, r, c] = X_pix[i, feat_j]

        return imgs
