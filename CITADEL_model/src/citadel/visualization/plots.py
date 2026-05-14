"""
CITADEL Visualization
======================
Matplotlib-based plotting utilities for experiment analysis.
All plots saved as high-resolution PNGs.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# Publication-quality defaults
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.figsize": (8, 6),
})


def _savefig(fig, path):
    """Save figure and close."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [Plot] Saved: {path}")


def plot_result_matrix(R, save_path):
    """Heatmap of the CL result matrix R[i,j] PR-AUC values."""
    c = R.shape[0]
    fig, ax = plt.subplots(figsize=(7, 6))
    cmap = LinearSegmentedColormap.from_list("citadel",
        ["#1a1a2e", "#16213e", "#0f3460", "#e94560", "#ffcc00"])
    im = ax.imshow(R, cmap=cmap, vmin=0, vmax=1, aspect="equal")
    for i in range(c):
        for j in range(c):
            val = R[i, j]
            if val > 0:
                color = "white" if val < 0.6 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                        fontsize=10, color=color, fontweight="bold")
    ax.set_xticks(range(c)); ax.set_yticks(range(c))
    ax.set_xticklabels([f"Task {j}" for j in range(c)])
    ax.set_yticklabels([f"After T{i}" for i in range(c)])
    ax.set_xlabel("Evaluated on Task"); ax.set_ylabel("Model State")
    ax.set_title("CITADEL Result Matrix R — PR-AUC")
    fig.colorbar(im, ax=ax, shrink=0.8, label="PR-AUC")
    _savefig(fig, save_path)


def plot_training_losses(task_losses, save_path):
    """Per-task MAE training loss curves."""
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(task_losses)))
    for i, losses in enumerate(task_losses):
        if losses:
            ax.plot(range(1, len(losses)+1), losses, label=f"Task {i}",
                    color=colors[i], linewidth=2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Masked MSE Loss")
    ax.set_title("MAE Training Loss per Task")
    ax.legend(); ax.grid(True, alpha=0.3)
    _savefig(fig, save_path)


def plot_feature_importance(scores, feature_names, top_k, save_path):
    """PCA loading magnitude bar chart."""
    idx = np.argsort(scores)[::-1][:top_k]
    fig, ax = plt.subplots(figsize=(10, 5))
    names = [feature_names[i] for i in idx]
    vals = scores[idx]
    bars = ax.barh(range(len(names)), vals, color=plt.cm.plasma(
        np.linspace(0.3, 0.9, len(names))))
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8)
    ax.invert_yaxis(); ax.set_xlabel("Loading Magnitude R(x)")
    ax.set_title(f"Top-{top_k} Features by PCA Loading Magnitude")
    ax.grid(True, axis="x", alpha=0.3)
    _savefig(fig, save_path)


def plot_feature_grid(feature_coords, img_size, feature_names, save_path):
    """t-SNE feature coordinate mapping on the pixel grid."""
    fig, ax = plt.subplots(figsize=(7, 7))
    grid = np.zeros((img_size, img_size))
    for idx, (r, c) in enumerate(feature_coords):
        grid[r, c] = idx + 1
    ax.imshow(grid, cmap="Blues", interpolation="nearest")
    for idx, (r, c) in enumerate(feature_coords):
        name = feature_names[idx] if idx < len(feature_names) else str(idx)
        ax.text(c, r, name[:6], ha="center", va="center", fontsize=6,
                color="darkred", fontweight="bold")
    ax.set_title(f"Feature → Pixel Mapping ({img_size}×{img_size} Grid)")
    ax.set_xticks(range(img_size)); ax.set_yticks(range(img_size))
    ax.grid(True, alpha=0.3)
    _savefig(fig, save_path)


def plot_latent_space(Z_benign, Z_attack, save_path):
    """2D PCA projection of latent features (benign vs attack)."""
    from sklearn.decomposition import PCA
    Z_all = np.vstack([Z_benign, Z_attack])
    labels = np.concatenate([np.zeros(len(Z_benign)), np.ones(len(Z_attack))])
    pca = PCA(n_components=2)
    Z_2d = pca.fit_transform(Z_all)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(Z_2d[labels==0, 0], Z_2d[labels==0, 1], c="#2196F3",
               alpha=0.4, s=10, label="Benign")
    ax.scatter(Z_2d[labels==1, 0], Z_2d[labels==1, 1], c="#F44336",
               alpha=0.4, s=10, label="Attack")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")
    ax.set_title("Latent Space — Benign vs Attack (PCA)")
    ax.legend(); ax.grid(True, alpha=0.3)
    _savefig(fig, save_path)


def plot_memory_levels(hier_mem, save_path):
    """Histogram of samples per hierarchical memory level."""
    counts = [len(L) if L is not None else 0 for L in hier_mem.levels]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = plt.cm.cool(np.linspace(0.2, 0.9, len(counts)))
    ax.bar(range(len(counts)), counts, color=colors, edgecolor="white")
    ax.set_xlabel("Memory Level"); ax.set_ylabel("Sample Count")
    ax.set_title("Hierarchical Memory — Samples per Level")
    ax.set_xticks(range(len(counts)))
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(fig, save_path)


def plot_cl_metrics(metrics_dict, save_path):
    """Bar chart of CL metrics (LL-PR-AUC, BWT, FWT)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    names = list(metrics_dict.keys())
    vals = list(metrics_dict.values())
    colors = ["#2196F3", "#4CAF50", "#FF9800"]
    bars = ax.bar(names, vals, color=colors[:len(names)], edgecolor="white",
                  width=0.5)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f"{val:.4f}", ha="center", va="bottom", fontweight="bold")
    ax.set_ylabel("Score"); ax.set_title("Continual Learning Metrics")
    ax.set_ylim(min(0, min(vals)-0.1), max(vals)+0.15)
    ax.grid(True, axis="y", alpha=0.3)
    _savefig(fig, save_path)


def generate_all_plots(pipeline, feature_sel, feature_names,
                       task_tests, cl_metrics, output_dir):
    """Generate all visualization outputs."""
    plots_dir = os.path.join(output_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)

    print("\n  Generating visualizations ...")

    # 1. Result matrix heatmap
    plot_result_matrix(pipeline.R,
        os.path.join(plots_dir, "result_matrix.png"))

    # 2. Training loss curves
    plot_training_losses(pipeline.task_losses,
        os.path.join(plots_dir, "training_losses.png"))

    # 3. Feature importance
    if feature_sel.feature_scores_ is not None:
        plot_feature_importance(
            feature_sel.feature_scores_, feature_names,
            len(feature_sel.selected_features_),
            os.path.join(plots_dir, "feature_importance.png"))

    # 4. Feature grid mapping
    if pipeline.img_mapper.feature_coords_ is not None:
        sel_names = feature_sel.selected_features_ or []
        plot_feature_grid(
            pipeline.img_mapper.feature_coords_,
            pipeline.img_mapper.img_size,
            sel_names,
            os.path.join(plots_dir, "feature_grid.png"))

    # 5. Latent space visualization (last task)
    if task_tests:
        X_test, y_test = task_tests[-1]
        X_test_img = pipeline.img_mapper.transform(X_test)
        from citadel.models.mae import extract_latent as el
        Z_test = el(pipeline.mae, X_test_img)
        Z_b = Z_test[y_test == 0]
        Z_a = Z_test[y_test == 1]
        if len(Z_b) > 0 and len(Z_a) > 0:
            plot_latent_space(Z_b, Z_a,
                os.path.join(plots_dir, "latent_space.png"))

    # 6. Memory levels
    plot_memory_levels(pipeline.hier,
        os.path.join(plots_dir, "memory_levels.png"))

    # 7. CL metrics bar chart
    plot_cl_metrics(cl_metrics,
        os.path.join(plots_dir, "cl_metrics.png"))

    print(f"  All plots saved to {plots_dir}/")
