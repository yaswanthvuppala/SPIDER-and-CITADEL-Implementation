"""
CITADEL Concept Creator
========================
Simulates non-stationary IoT data streams by clustering benign and
attack data into concepts/tasks for continual learning evaluation.

Uses K-Means clustering followed by greedy centroid-distance matching
to pair benign clusters with attack clusters.
"""

import numpy as np
from sklearn.cluster import KMeans


class ConceptCreator:
    """Create paired (benign, attack) concept tasks via K-Means clustering.

    Algorithm:
    1. K-Means cluster benign data into c clusters (φ_1 ... φ_c)
    2. K-Means cluster attack data into c clusters (γ_1 ... γ_c)
    3. Greedy match: for each φ_i, find nearest unmatched γ_j by centroid distance

    Parameters
    ----------
    n_concepts : int
        Number of concepts/tasks to create (default: 5).
    random_state : int
        Random seed for reproducibility.
    """

    def __init__(self, n_concepts: int = 5, random_state: int = 42):
        self.c = n_concepts
        self.rs = random_state

    def create(self, X: np.ndarray, y: np.ndarray) -> list:
        """Create concept tasks from labeled data.

        Parameters
        ----------
        X : np.ndarray
            Full feature matrix (N, d).
        y : np.ndarray
            Binary labels (0=benign, 1=attack).

        Returns
        -------
        tasks : list of tuples
            Each task is (benign_indices, attack_indices,
                          X_benign_cluster, X_attack_cluster)
        """
        X_norm = X[y == 0]
        X_anom = X[y == 1]

        print(f"  [ConceptCreator] Benign samples: {len(X_norm)}, "
              f"Attack samples: {len(X_anom)}")

        # Cluster separately
        phi = self._cluster(X_norm, "benign")
        gamma = self._cluster(X_anom, "attack")

        # Greedy match
        tasks = self._match(phi, gamma, X_norm, X_anom)

        for i, (bi, ai, xb, xa) in enumerate(tasks):
            print(f"  [ConceptCreator] Task {i}: "
                  f"benign={len(xb)}, attack={len(xa)}")

        return tasks

    def _cluster(self, X: np.ndarray, name: str) -> dict:
        """K-Means clustering.

        Parameters
        ----------
        X : np.ndarray
            Data matrix.
        name : str
            Label for logging.

        Returns
        -------
        clusters : dict
            Mapping from cluster_id → array of sample indices.
        """
        n_clusters = min(self.c, len(X))
        km = KMeans(n_clusters=n_clusters, random_state=self.rs,
                    n_init=10)
        labels = km.fit_predict(X)
        clusters = {i: np.where(labels == i)[0]
                    for i in range(n_clusters)}
        print(f"  [ConceptCreator] Clustered {name}: "
              f"{[len(v) for v in clusters.values()]}")
        return clusters

    def _match(self, phi: dict, gamma: dict,
               X_norm: np.ndarray, X_anom: np.ndarray) -> list:
        """Greedy centroid-distance matching (Algorithm 1).

        For each benign cluster φ_i, find the nearest unmatched
        attack cluster γ_j by Euclidean centroid distance.

        Returns
        -------
        tasks : list of tuples
        """
        tasks = []
        used = set()

        for i in range(self.c):
            c_phi = X_norm[phi[i]].mean(axis=0)  # Benign centroid
            best_j = None
            best_dist = np.inf

            for j in range(self.c):
                if j in used:
                    continue
                c_gam = X_anom[gamma[j]].mean(axis=0)  # Attack centroid
                dist = np.linalg.norm(c_phi - c_gam)
                if dist < best_dist:
                    best_dist = dist
                    best_j = j

            tasks.append((
                phi[i],          # benign indices
                gamma[best_j],   # attack indices
                X_norm[phi[i]],  # benign data
                X_anom[gamma[best_j]],  # attack data
            ))
            used.add(best_j)

        return tasks
