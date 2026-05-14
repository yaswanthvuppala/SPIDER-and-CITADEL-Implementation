"""
CITADEL Evaluation Metrics
============================
Continual Learning metrics computed from the result matrix R ∈ R^{c×c}:
  - Lifelong PR-AUC (LL PR-AUC)
  - Backward Transfer (BWT)
  - Forward Transfer (FWT)
"""

import numpy as np


class CLMetrics:
    """Compute CL metrics from the lower-triangular result matrix.

    R[i, j] = PR-AUC of model after training on task i, evaluated on task j.
    Only valid for j ≤ i (tasks seen so far).

    Parameters
    ----------
    R : np.ndarray
        Result matrix of shape (c, c).
    """

    def __init__(self, R: np.ndarray):
        self.R = R
        self.c = R.shape[0]

    def lifelong_pr_auc(self) -> float:
        """Average PR-AUC over all valid (i, j) entries where j ≤ i."""
        total, count = 0.0, 0
        for i in range(self.c):
            for j in range(i + 1):
                total += self.R[i, j]
                count += 1
        return total / count if count else 0.0

    def backward_transfer(self) -> float:
        """BWT = avg(R[i,j] - R[j,j]) for i > j.

        Measures retention: positive = no forgetting.
        """
        vals = []
        for i in range(1, self.c):
            for j in range(i):
                vals.append(self.R[i, j] - self.R[j, j])
        return float(np.mean(vals)) if vals else 0.0

    def forward_transfer(self) -> float:
        """FWT = avg(R[i,j]) for j > i.

        Measures generalization to unseen tasks.
        Note: these entries must be filled during evaluation.
        """
        vals = []
        for i in range(self.c - 1):
            for j in range(i + 1, self.c):
                if self.R[i, j] != 0:
                    vals.append(self.R[i, j])
        return float(np.mean(vals)) if vals else 0.0

    def report(self) -> dict:
        """Generate a complete metrics report."""
        return {
            "LL_PR_AUC": round(self.lifelong_pr_auc(), 4),
            "BWT": round(self.backward_transfer(), 4),
            "FWT": round(self.forward_transfer(), 4),
        }

    def __str__(self):
        r = self.report()
        return (f"CL Metrics:\n"
                f"  LL PR-AUC : {r['LL_PR_AUC']:.4f}\n"
                f"  BWT       : {r['BWT']:.4f}\n"
                f"  FWT       : {r['FWT']:.4f}")
