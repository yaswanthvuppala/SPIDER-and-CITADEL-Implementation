from sklearn.metrics import average_precision_score, roc_auc_score


def binary_auc_metrics(y_true, y_score) -> dict[str, float]:
    """Compute standard binary anomaly-detection AUC metrics."""
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
    }

