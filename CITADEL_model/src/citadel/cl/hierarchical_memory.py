"""
CITADEL Hierarchical Memory
=============================
L-level memory hierarchy with exponential level assignment and
geometric capacity allocation. Drift severity determines level;
K-Means centroid-nearest selection populates each level.
"""

import numpy as np
from sklearn.cluster import KMeans


class HierarchicalMemory:
    """Hierarchical memory buffer with drift-aware level assignment.

    Parameters
    ----------
    capacity : int  — Total buffer size (default 5000).
    L_max : int     — Number of hierarchy levels (default 10).
    lam : float     — Exponential mapping parameter λ (default 5.5).
    gamma : float   — Geometric allocation ratio γ (default 2.0).
    """

    def __init__(self, capacity=5000, L_max=10, lam=5.5, gamma=2.0):
        self.capacity = capacity
        self.L_max = L_max
        self.lam = lam
        self.gamma = gamma
        self.levels = [None] * L_max

    def assign_level(self, severity: float) -> int:
        """Map drift severity ∈ [0,1] to level index ∈ [0, L_max-1]."""
        L_min = 1
        num = np.exp(self.lam * severity) - 1
        denom = np.exp(self.lam) - 1
        raw = L_min + (self.L_max - L_min) * (num / denom) + 0.5
        return int(np.clip(np.floor(raw), L_min, self.L_max)) - 1

    def _level_alloc(self, level_idx: int) -> int:
        """Geometric capacity allocation for a given level."""
        total = sum(1 / (self.gamma ** j) for j in range(self.L_max))
        frac = (1 / (self.gamma ** level_idx)) / total
        return max(1, int(self.capacity * frac))

    def update(self, X_new: np.ndarray, severity: float):
        """Update a level with new data based on drift severity.

        Uses K-Means centroid-nearest selection to pick representative
        samples for the assigned level.
        """
        level = self.assign_level(severity)
        alloc = self._level_alloc(level)

        if len(X_new) <= alloc:
            # Data fits entirely — just store it
            self.levels[level] = X_new.copy()
            return self

        # Cap K-Means clusters for performance (max 200)
        n_clusters = min(alloc, len(X_new), 200)
        if n_clusters < 1:
            return self

        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=n_clusters, n_init=3,
                             random_state=42, batch_size=256)
        km.fit(X_new)

        # Find nearest sample to each centroid
        dists = np.linalg.norm(
            X_new[:, None] - km.cluster_centers_[None], axis=2)
        selected = np.unique(np.argmin(dists, axis=0))

        # If we need more than what KMeans gave, add random samples
        if len(selected) < alloc:
            remaining = np.setdiff1d(np.arange(len(X_new)), selected)
            extra = min(alloc - len(selected), len(remaining))
            if extra > 0:
                extra_idx = np.random.choice(remaining, extra, replace=False)
                selected = np.concatenate([selected, extra_idx])

        self.levels[level] = X_new[selected[:alloc]]
        return self

    @property
    def buffer(self) -> np.ndarray:
        """Concatenated view of all non-empty levels, capped at capacity."""
        parts = [L for L in self.levels if L is not None and len(L) > 0]
        if not parts:
            return np.empty((0,))
        return np.vstack(parts)[:self.capacity]
