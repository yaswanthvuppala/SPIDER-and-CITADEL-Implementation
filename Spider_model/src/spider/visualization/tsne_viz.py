import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
import os

def plot_tsne(activations, labels, task_id, output_dir="results"):
    os.makedirs(output_dir, exist_ok=True)
    
    tsne = TSNE(n_components=2, random_state=42)
    embedded = tsne.fit_transform(activations)
    
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(embedded[:, 0], embedded[:, 1], c=labels, cmap='coolwarm', alpha=0.6)
    plt.legend(handles=scatter.legend_elements()[0], labels=['Benign', 'Attack'])
    plt.title(f"t-SNE of Activations - Task {task_id}")
    
    plt.savefig(os.path.join(output_dir, f"tsne_task_{task_id}.png"), dpi=300, bbox_inches='tight')
    plt.close()
