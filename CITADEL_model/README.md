# CITADEL — Continual Anomaly Detection for IoT Intrusion Detection

**Self-Supervised Learning + Continual Learning Research Framework**

## Overview

CITADEL implements a continual anomaly detection pipeline for IoT network intrusion detection. It combines:

- **Masked Autoencoder (MAE)** for self-supervised representation learning on benign network flows
- **Local Outlier Factor (LOF)** for density-based novelty detection in latent space
- **Hierarchical Memory** with KL-divergence strategic sampling/forgetting
- **Concept-based Continual Learning** with drift detection and sequential task evaluation

## Architecture

```
Raw CSV Data
    │
    ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  Data Loader     │────▶│  PCA Feature     │────▶│  DeepInsight     │
│  (MinMax Norm)   │     │  Selector (k=31) │     │  t-SNE → 8×8 img │
└──────────────────┘     └──────────────────┘     └──────────────────┘
                                                          │
    ┌─────────────────────────────────────────────────────┘
    ▼
┌──────────────────┐     ┌──────────────────┐
│  Masked AE       │────▶│  LOF Novelty     │────▶ Anomaly Predictions
│  (Conv, 75% mask)│     │  Detector        │
└──────────────────┘     └──────────────────┘
    │
    ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────────┐
│  K-Means Concept │────▶│  KL Memory       │────▶│  Hierarchical    │
│  Creator (c=5)   │     │  Manager         │     │  Buffer (L=10)   │
└──────────────────┘     └──────────────────┘     └──────────────────┘
    │
    ▼
┌──────────────────┐
│  CL Evaluation   │────▶ LL PR-AUC, BWT, FWT
│  (Result Matrix) │
└──────────────────┘
```

## Quick Start

```bash
# Install dependencies
pip install -r ../requirements-common.txt
pip install -r requirements.txt
pip install -e .

# Run full pipeline (with sample limit for quick test)
python scripts/run_citadel.py --max-samples 5000

# Run full pipeline (all data)
python scripts/run_citadel.py

# Run ablation studies
python scripts/run_ablation.py --ablation mask_ratio --max-samples 5000
python scripts/run_ablation.py --ablation all --max-samples 5000
```

## Configuration

Edit `configs/default.yaml` to change hyperparameters:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `feature_selection.top_k` | 31 | Number of PCA-selected features |
| `mae.latent_dim` | 64 | MAE bottleneck dimensionality |
| `mae.mask_ratio` | 0.75 | Fraction of pixels masked |
| `mae.epochs` | 20 | Training epochs per task |
| `lof.n_neighbors` | 20 | LOF neighborhood size |
| `continual_learning.n_concepts` | 5 | Number of CL tasks |
| `continual_learning.memory_capacity` | 5000 | Replay buffer size |

## Outputs

After running, check the `outputs/` directory:

```
outputs/
├── checkpoints/         # MAE encoder weights per task
│   ├── encoder_task0.weights.h5
│   └── ...
├── results/
│   ├── results.json     # Per-task metrics
│   └── summary.json     # Final summary with config
└── plots/
    ├── result_matrix.png       # R[i,j] PR-AUC heatmap
    ├── training_losses.png     # MAE loss curves per task
    ├── feature_importance.png  # PCA loading magnitudes
    ├── feature_grid.png        # Feature-to-pixel mapping
    ├── latent_space.png        # Benign vs attack in 2D
    ├── memory_levels.png       # Hierarchical buffer distribution
    └── cl_metrics.png          # LL-PR-AUC, BWT, FWT bar chart
```

## Ablation Studies

Available ablations:

| Name | Values Tested | Description |
|------|--------------|-------------|
| `mask_ratio` | 0.25, 0.50, 0.75, 0.90 | MAE masking ratio |
| `latent_dim` | 32, 64, 128 | Bottleneck dimensionality |
| `n_concepts` | 3, 5, 7 | Number of CL tasks |
| `memory_size` | 1000, 3000, 5000, 8000 | Replay buffer capacity |
| `no_memory` | 0 | Baseline without replay |

## Project Structure

```
src/citadel/
├── data/
│   ├── loader.py               # Dataset loading & normalization
│   ├── feature_selector.py     # PCA-based feature ranking
│   └── tabular_to_image.py     # DeepInsight t-SNE mapper
├── models/
│   ├── mae.py                  # Masked Autoencoder
│   └── novelty_detector.py     # LOF novelty detector
├── cl/
│   ├── concept_creator.py      # K-Means concept matching
│   ├── memory_manager.py       # KL-divergence memory management
│   └── hierarchical_memory.py  # Level-based memory allocation
├── training/
│   └── pipeline.py             # Full CITADEL training loop
├── evaluation/
│   └── metrics.py              # LL PR-AUC, BWT, FWT
├── visualization/
│   └── plots.py                # Matplotlib visualizations
├── config/
│   └── default.yaml            # Hyperparameters
└── experiments/
    ├── run_citadel.py          # Main entry point
    └── run_ablation.py         # Ablation studies
```

## Requirements

- Python ≥ 3.10
- TensorFlow ≥ 2.13
- scikit-learn ≥ 1.3
- SciPy ≥ 1.11
- pandas ≥ 2.0
- NumPy ≥ 1.24
- Matplotlib ≥ 3.7
- PyYAML ≥ 6.0

## Citation

```bibtex
@article{citadel2025,
  title={CITADEL: Continual Anomaly Detection for IoT Intrusion Detection
         using Self-Supervised Learning and Continual Learning},
  year={2025},
}
```
