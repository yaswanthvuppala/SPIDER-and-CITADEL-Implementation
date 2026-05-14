import argparse
import yaml
import os
import sys
from pathlib import Path
import numpy as np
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
from spider.visualization.plots import plot_continual_learning_matrix

def main():
    parser = argparse.ArgumentParser(description="Train SPIDER Framework")
    parser.add_argument("--dataset", type=str, default="KDDCUP99", help="Dataset name")
    parser.add_argument("--labeled_ratio", type=float, default=0.20, help="Ratio of labeled data")
    parser.add_argument("--train_csv", type=str, help="Path to training CSV")
    parser.add_argument("--test_csv", type=str, help="Path to testing CSV")
    parser.add_argument("--epochs", type=int, default=100, help="Max epochs per task")
    parser.add_argument("--mock_data", action="store_true", help="Generate mock dataset if CSV is missing")
    args = parser.parse_args()

    # Map dataset names to config filenames
    config_name = args.dataset.lower().replace("-", "_")
    config_path = PROJECT_ROOT / "configs" / f"{config_name}.yaml"
    if not os.path.exists(config_path):
        print(f"Warning: Config {config_path} not found. Using defaults.")
        config = {"hidden_units": [100, 250, 50], "features": 38}
    else:
        with open(config_path, "r", encoding="utf-8") as f:
            config = yaml.safe_load(f)

    print(f"--- Starting SPIDER on {args.dataset} ---")
    datamodule = NIDDataModule(dataset_name=args.dataset, labeled_ratio=args.labeled_ratio)
    
    if args.mock_data:
        X, y = datamodule.generate_mock_data()
        tasks = datamodule.create_tasks(X, y)
    else:
        if args.train_csv and args.test_csv:
            print(f"Loading Train: {args.train_csv} and Test: {args.test_csv}")
            X_train, y_train = datamodule.load_and_preprocess(args.train_csv)
            X_test, y_test = datamodule.load_and_preprocess(args.test_csv)
            # Create tasks from training set
            tasks = datamodule.create_tasks(X_train, y_train)
            # Override task test sets with a split of the global test set if desired, 
            # or just add a global test evaluator.
            # For CL properties, we need to see forgetting. 
            # We will shuffle and split the test set into same number of tasks to evaluate forgetting.
            test_indices = np.random.permutation(len(X_test))
            test_splits = np.array_split(test_indices, len(tasks))
            for i, idx in enumerate(test_splits):
                tasks[i]["X_test"] = X_test[idx]
                tasks[i]["y_test"] = y_test[idx]
                tasks[i]["test_ds"] = tf.data.Dataset.from_tensor_slices((X_test[idx], y_test[idx])).batch(512)
        else:
            csv_path = REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv"
            X, y = datamodule.load_and_preprocess(csv_path)
            tasks = datamodule.create_tasks(X, y)
    
    # Use actual feature count from loaded data
    actual_features = datamodule.config["features"]

    def model_fn():
        return build_fc_model(input_dim=actual_features, hidden_units=config.get("hidden_units", [100, 250, 50]))

    gpm = GradientProjectionMemory(threshold=config.get("gpm_threshold", 0.97))
    trainer = SPIDERTrainer(model_fn=model_fn, gpm=gpm, max_epochs=args.epochs, labeled_ratio=args.labeled_ratio)

    evaluator = SPIDEREvaluator()
    metrics_history = []

    for t, task in enumerate(tasks):
        print(f"\n[Task {t+1}/{len(tasks)}] Training (CIR: {task['cir']:.2f})")
        trainer.train_task(
            task_id=task["task_id"],
            X_labeled=task["X_labeled"],
            y_labeled=task["y_labeled"],
            X_unlabeled=task["X_unlabeled"],
            X_val=task["X_val"],
            y_val=task["y_val"]
        )

        # Continual Learning Property Check: Evaluate on ALL tasks seen SO FAR
        print(f"Evaluating Task {t+1} performance on all tasks to check for forgetting...")
        current_metrics = {}
        for prev_t in range(t + 1):
            res = evaluator.evaluate(trainer.model, [tasks[prev_t]])
            current_metrics[f"Task_{prev_t+1}"] = res["PR-AUC(A)"]
        
        metrics_history.append(current_metrics)
        
        # Print progress table
        print(f"--- Performance Matrix (PR-AUC Attack) after Task {t+1} ---")
        header = "      " + "".join([f"Task {i+1}  " for i in range(t+1)])
        print(header)
        row = f"Model " + "".join([f"{current_metrics[f'Task_{i+1}']:.4f}  " for i in range(t+1)])
        print(row)

    print("\n--- Final Results Matrix ---")
    for i, m in enumerate(metrics_history):
        row = f"After Task {i+1}: " + " | ".join([f"T{j+1}: {m.get(f'Task_{j+1}', 0):.4f}" for j in range(len(tasks)) if f'Task_{j+1}' in m])
        print(row)
    
    final_res = evaluator.evaluate(trainer.model, tasks)
    print("\nFinal Global Results:", final_res)

    # Generate the stability plot
    plot_dir = PROJECT_ROOT / "outputs" / "plots"
    plot_continual_learning_matrix(metrics_history, args.dataset, output_dir=str(plot_dir))
    print(f"\nContinual learning stability plot saved to {plot_dir / (args.dataset + '_cl_stability.png')}")

if __name__ == "__main__":
    main()
