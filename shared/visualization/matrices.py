from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def save_result_matrix(matrix: np.ndarray, output_path: str | Path, title: str) -> None:
    """Save a compact heatmap for a continual-learning result matrix."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("Evaluated task")
    ax.set_ylabel("Training step")
    fig.colorbar(image, ax=ax, label="PR-AUC")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

