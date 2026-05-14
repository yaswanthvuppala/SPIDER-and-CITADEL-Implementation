from sklearn.metrics import roc_auc_score, average_precision_score

def compute_metrics(y_true, y_score):
    return {
        "ROC-AUC":   roc_auc_score(y_true, y_score),
        "PR-AUC(A)": average_precision_score(y_true, y_score, pos_label=1),
        "PR-AUC(B)": average_precision_score(1 - y_true, 1 - y_score, pos_label=1),
    }
