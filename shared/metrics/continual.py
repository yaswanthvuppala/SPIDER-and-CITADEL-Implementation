import numpy as np


def lower_last_pr_auc(result_matrix: np.ndarray) -> float:
    """Mean performance on the final row of a continual-learning result matrix."""
    if result_matrix.size == 0:
        return 0.0
    return float(np.mean(result_matrix[-1, :]))


def backward_transfer(result_matrix: np.ndarray) -> float:
    """Average change from initial task performance to final retained performance."""
    if result_matrix.shape[0] < 2:
        return 0.0
    deltas = []
    for task_id in range(result_matrix.shape[1] - 1):
        deltas.append(result_matrix[-1, task_id] - result_matrix[task_id, task_id])
    return float(np.mean(deltas)) if deltas else 0.0

