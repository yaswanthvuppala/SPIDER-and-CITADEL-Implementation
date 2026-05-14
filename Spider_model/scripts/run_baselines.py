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
from spider.training.baselines.ewc import EWCTrainer
from spider.training.baselines.agem import AGEMTrainer
from spider.training.baselines.mir import MIRTrainer
from spider.training.baselines.cbrs import CBRSTrainer
from spider.training.baselines.plcil import PLCILTrainer
from spider.evaluation.evaluator import SPIDEREvaluator

def main():
    parser = argparse.ArgumentParser(description="Run Baselines")
    parser.add_argument("--dataset", type=str, default="KDDCUP99")
    parser.add_argument("--mock_data", action="store_true")
    args = parser.parse_args()

    config_path = PROJECT_ROOT / "configs" / f"{args.dataset.lower()}.yaml"
    if not os.path.exists(config_path):
        config = {"hidden_units": [100, 250, 50], "features": 38}
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    datamodule = NIDDataModule(dataset_name=args.dataset)
    if args.mock_data:
        X, y = datamodule.generate_mock_data()
    else:
        X, y = datamodule.load_and_preprocess(REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv")

    tasks = datamodule.create_tasks(X, y)

    def model_fn():
        return build_fc_model(input_dim=config["features"], hidden_units=config.get("hidden_units", [100, 250, 50]))

    baselines = {
        "EWC": EWCTrainer(model_fn, max_epochs=2), # low epochs for demo
        "A-GEM": AGEMTrainer(model_fn, max_epochs=2),
        "MIR": MIRTrainer(model_fn, max_epochs=2),
        "CBRS": CBRSTrainer(model_fn, max_epochs=2),
        "PLCIL": PLCILTrainer(model_fn, max_epochs=2),
    }

    evaluator = SPIDEREvaluator()
    all_results = {}

    for name, trainer in baselines.items():
        print(f"--- Running {name} Baseline ---")
        for task in tasks:
            print(f"  Task {task['task_id']+1}")
            trainer.train_task(
                task_id=task["task_id"],
                X_labeled=task["X_labeled"],
                y_labeled=task["y_labeled"],
                X_unlabeled=task["X_unlabeled"],
                X_val=task["X_val"],
                y_val=task["y_val"]
            )
        results = evaluator.evaluate(trainer.model, tasks)
        all_results[name] = results
        print(f"{name} Results:", results)

    print("\n--- Summary ---")
    for k, v in all_results.items():
        print(f"{k}: PR-AUC(A) = {v['PR-AUC(A)']:.4f}")

if __name__ == "__main__":
    main()
