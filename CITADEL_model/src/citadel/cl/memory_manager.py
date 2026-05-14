"""
CITADEL Memory Manager
=======================
Strategic forgetting and sampling via KL-divergence plus KS drift detection.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.stats import ks_2samp


def kl_divergence_binned(p_hist, q_hist):
    """KL(P || Q) between two histograms."""
    eps = 1e-8
    p = np.array(p_hist, dtype=float) + eps
    q = np.array(q_hist, dtype=float) + eps
    p /= p.sum(); q /= q.sum()
    return float(np.sum(p * np.log(p / q)))


class MemoryManager:
    """KL-divergence based replay buffer management.

    Parameters
    ----------
    capacity : int  — Max buffer size (default 5000).
    quota : int     — Samples to forget/add per update (default 1000).
    n_bins : int    — Histogram bins for KL (default 20).
    """

    def __init__(self, capacity=5000, quota=1000, n_bins=20):
        self.capacity = capacity
        self.quota = quota
        self.n_bins = n_bins
        self.buffer = None

    def detect_drift(self, X_new, alpha=0.05):
        """KS-test drift detection. Returns (drifted, severity)."""
        if self.buffer is None or len(self.buffer) == 0:
            return True, 1.0
        d = min(X_new.shape[1], self.buffer.shape[1])
        stats, pvals = [], []
        for j in range(d):
            r = ks_2samp(self.buffer[:, j], X_new[:, j])
            stats.append(r.statistic); pvals.append(r.pvalue)
        return any(p < alpha for p in pvals), float(np.mean(stats))

    def _weighted_hist(self, X, weights, bins):
        """Per-feature weighted histograms."""
        return [np.histogram(X[:, j], bins=bins, weights=weights,
                             density=False)[0]
                for j in range(X.shape[1])]

    def strategic_forget(self, M_temp, X_new):
        """Remove divergent samples from memory using K-Means representative selection."""
        n = len(M_temp)
        if n <= self.quota:
            return M_temp
            
        keep_count = n - self.quota
        n_clusters = min(keep_count, 200)
        
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=42, batch_size=256)
        km.fit(M_temp)
        
        dists = np.linalg.norm(M_temp[:, None] - km.cluster_centers_[None], axis=2)
        selected = np.unique(np.argmin(dists, axis=0))
        
        if len(selected) < keep_count:
            remaining = np.setdiff1d(np.arange(n), selected)
            extra = min(keep_count - len(selected), len(remaining))
            if extra > 0:
                extra_idx = np.random.choice(remaining, extra, replace=False)
                selected = np.concatenate([selected, extra_idx])
                
        return M_temp[selected[:keep_count]]

    def strategic_sample(self, M_temp, X_new):
        """Select representative new samples to add using K-Means selection."""
        m = len(X_new)
        add_count = min(self.quota, m)
        if len(M_temp) == 0:
            return X_new[np.random.permutation(m)[:add_count]]
            
        n_clusters = min(add_count, 200)
        from sklearn.cluster import MiniBatchKMeans
        km = MiniBatchKMeans(n_clusters=n_clusters, n_init=3, random_state=42, batch_size=256)
        km.fit(X_new)
        
        dists = np.linalg.norm(X_new[:, None] - km.cluster_centers_[None], axis=2)
        selected = np.unique(np.argmin(dists, axis=0))
        
        if len(selected) < add_count:
            remaining = np.setdiff1d(np.arange(m), selected)
            extra = min(add_count - len(selected), len(remaining))
            if extra > 0:
                extra_idx = np.random.choice(remaining, extra, replace=False)
                selected = np.concatenate([selected, extra_idx])
                
        result = np.vstack([M_temp, X_new[selected[:add_count]]])
        return result[-self.capacity:] if len(result) > self.capacity else result
