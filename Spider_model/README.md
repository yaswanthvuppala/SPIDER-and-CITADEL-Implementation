# SPIDER Framework

Semi-supervised Privacy-preserving Intrusion Detection with Drift-aware Continual Learning.
This repository contains a full terminal-executable ML research implementation in TensorFlow 2.x.

## Setup Instructions

1. Create a Python 3.10+ virtual environment.
2. Install dependencies:
   ```bash
   pip install -r ../requirements-common.txt
   pip install -r requirements.txt
   pip install -e .
   ```

## Dataset Preparation

Datasets should be placed in the monorepo `datasets/raw/` directory. 
If datasets are missing, running the scripts with `--mock_data` will generate a mock dataset to test the pipeline.

## Training Commands

Run the main SPIDER framework:
```bash
python scripts/train_spider.py --dataset KDDCUP99 --labeled_ratio 0.2 --epochs 100
```
Use `--mock_data` if you don't have the CSV files.

## Experiment Commands

Run baselines:
```bash
python scripts/run_baselines.py --dataset KDDCUP99
```

Run ablation studies:
```bash
python scripts/ablation_study.py --dataset KDDCUP99
```

## Folder Structure
- `configs/`: YAML configurations for datasets.
- `src/spider/dataloaders/`: Data loading, preprocessing, and task splitting.
- `src/spider/models/`: TensorFlow model architectures (FC, AlexNet).
- `src/spider/`: Core SPIDER components (GPM, Trainer, Buffer, PseudoLabeler).
- `src/spider/training/baselines/`: Continual learning baselines.
- `src/spider/evaluation/`: Metrics and evaluator.
- `src/spider/visualization/`: Plotting tools.
- `scripts/`: Entrypoints for training and experiments.
- `tests/`: Unit tests.
