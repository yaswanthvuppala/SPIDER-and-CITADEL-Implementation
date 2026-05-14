import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

def plot_pr_auc_curves(results_dict, dataset_name, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    
    # results_dict expected to have method -> {metric: value}
    methods = list(results_dict.keys())
    pr_auc = [results_dict[m]["PR-AUC(A)"] for m in methods]
    
    plt.figure(figsize=(10, 6))
    sns.barplot(x=methods, y=pr_auc, palette="viridis")
    plt.title(f"PR-AUC (Attack) Comparison on {dataset_name}")
    plt.ylabel("PR-AUC(A)")
    plt.ylim(0, 1.0)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_prauc.png"), dpi=300, bbox_inches='tight')
    plt.close()

def plot_continual_learning_matrix(metrics_history, dataset_name, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    
    n_tasks = len(metrics_history)
    for task_idx in range(n_tasks):
        task_name = f"Task_{task_idx+1}"
        
        # Extract the performance of this specific task over time
        x_epochs = list(range(task_idx + 1, n_tasks + 1))
        y_scores = [m.get(task_name, 0) for m in metrics_history[task_idx:]]
        
        plt.plot(x_epochs, y_scores, marker='o', label=f"Task {task_idx+1}")
        
    plt.title(f"Continual Learning Stability (PR-AUC Attack) on {dataset_name}")
    plt.xlabel("Tasks Learned So Far")
    plt.ylabel("PR-AUC(A)")
    plt.ylim(0, 1.05)
    plt.xticks(range(1, n_tasks + 1))
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"{dataset_name}_cl_stability.png"), dpi=300)
    plt.close()
