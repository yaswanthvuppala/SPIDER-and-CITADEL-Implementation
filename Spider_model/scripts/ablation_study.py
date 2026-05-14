import argparse
import yaml
import os
import sys
from pathlib import Path
import tensorflow as tf
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spider.dataloaders.nid_datamodule import NIDDataModule
from spider.models.fc_network import build_fc_model
from spider.gpm import GradientProjectionMemory
from spider.trainer import SPIDERTrainer
from spider.evaluation.evaluator import SPIDEREvaluator

def main():
    parser = argparse.ArgumentParser(description="Ablation Study")
    parser.add_argument("--dataset", type=str, default="KDDCUP99")
    parser.add_argument("--mock_data", action="store_true")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / "configs" / f"{args.dataset.lower()}.yaml"
    if not os.path.exists(config_path):
        config = {"hidden_units": [100, 250, 50], "features": 38}
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    # Ablation over labeled ratio
    ratios = [0.02, 0.10, 0.20]
    results_ratios = {}

    print("--- Running Labeled Ratio Ablation ---")
    for r in ratios:
        datamodule = NIDDataModule(dataset_name=args.dataset, labeled_ratio=r)
        if args.mock_data:
            X, y = datamodule.generate_mock_data()
        else:
            X, y = datamodule.load_and_preprocess(REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv")

        tasks = datamodule.create_tasks(X, y)
        
        def model_fn():
            return build_fc_model(input_dim=config["features"], hidden_units=config.get("hidden_units", [100, 250, 50]))

        gpm = GradientProjectionMemory(threshold=config.get("gpm_threshold", 0.97))
        trainer = SPIDERTrainer(model_fn=model_fn, gpm=gpm, max_epochs=2)

        for task in tasks:
            trainer.train_task(
                task_id=task["task_id"],
                X_labeled=task["X_labeled"],
                y_labeled=task["y_labeled"],
                X_unlabeled=task["X_unlabeled"],
                X_val=task["X_val"],
                y_val=task["y_val"]
            )

        evaluator = SPIDEREvaluator()
        results = evaluator.evaluate(trainer.model, tasks)
        results_ratios[r] = results
        print(f"Ratio {r}: PR-AUC(A) = {results['PR-AUC(A)']:.4f}")

if __name__ == "__main__":
    main()
