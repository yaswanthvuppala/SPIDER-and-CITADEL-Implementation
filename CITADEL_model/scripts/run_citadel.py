"""
CITADEL — Main Experiment Runner
==================================
Entry point for the full CITADEL continual anomaly detection pipeline.

Usage:
    python -m citadel.experiments.run_citadel
    python -m citadel.experiments.run_citadel --config citadel/config/default.yaml
    python -m citadel.experiments.run_citadel --max-samples 5000
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Suppress TF warnings
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from shared.configs.yaml import load_yaml
from shared.trainers.tensorflow import configure_tensorflow_runtime
from shared.utils.paths import resolve_repo_path


def setup_hardware(cfg):
    """Configure GPU and random seeds."""
    configure_tensorflow_runtime(cfg)


def load_config(config_path):
    """Load YAML configuration."""
    return load_yaml(config_path)


def main():
    parser = argparse.ArgumentParser(
        description="CITADEL — Continual Anomaly Detection Pipeline")
    parser.add_argument("--config", type=str,
                        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
                        help="Path to YAML config file")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Limit total samples (for quick testing)")
    parser.add_argument("--output-dir", type=str,
                        default=str(PROJECT_ROOT / "outputs"),
                        help="Output directory")
    parser.add_argument("--train_csv", type=str, help="Path to training CSV (overrides config)")
    parser.add_argument("--test_csv", type=str, help="Path to testing CSV (overrides config)")
    parser.add_argument("--dataset", type=str, choices=["KDDCUP99", "CICIDS2017"],
                        help="Load a built-in benchmark preset from the datasets folder")
    parser.add_argument("--dataset_root", type=str, default=str(REPO_ROOT / "datasets"),
                        help="Root containing benchmark dataset folders")
    args = parser.parse_args()

    print("=" * 65)
    print("  CITADEL — Continual Anomaly Detection for IoT IDS")
    print("  Self-Supervised Learning + Continual Learning")
    print("=" * 65)

    # ── Load config ──────────────────────────────────────────
    cfg = load_config(args.config)
    for key in ["base_dir", "checkpoints_dir", "results_dir", "plots_dir", "logs_dir"]:
        if key in cfg.get("output", {}):
            cfg["output"][key] = str(resolve_repo_path(cfg["output"][key], PROJECT_ROOT))
    setup_hardware(cfg)
    output_dir = str(Path(args.output_dir).expanduser().resolve())
    os.makedirs(output_dir, exist_ok=True)

    data_cfg = cfg["data"]
    fs_cfg = cfg["feature_selection"]
    img_cfg = cfg["tabular_to_image"]
    mae_cfg = cfg["mae"]
    lof_cfg = cfg["lof"]
    cl_cfg = cfg["continual_learning"]

    # ── 1. Load Data ─────────────────────────────────────────
    print("\n[STEP 1] Loading dataset ...")
    from citadel.data.loader import IntrusionDataLoader

    loader = IntrusionDataLoader(
        label_col=data_cfg["label_col"],
        drop_cols=data_cfg.get("drop_cols", []),
    )

    dataset_name = args.dataset or data_cfg.get("dataset_name")
    if dataset_name in {"KDDCUP99", "CICIDS2017"}:
        X, y, feature_names = loader.load_benchmark(
            dataset_name,
            dataset_root=args.dataset_root,
            random_state=cfg["hardware"]["seed"],
        )
        if args.max_samples and len(X) > args.max_samples:
            print(f"  Limiting to {args.max_samples} samples ...")
            rng = np.random.default_rng(cfg["hardware"]["seed"])
            idx = rng.choice(len(X), size=args.max_samples, replace=False)
            X, y = X[idx], y[idx]
    else:
        csv_paths = []
        if args.train_csv:
            csv_paths.append(args.train_csv)
        elif "train_path" in data_cfg:
            csv_paths.append(str(resolve_repo_path(data_cfg["train_path"], PROJECT_ROOT)))

        if args.test_csv:
            csv_paths.append(args.test_csv)
        elif "test_path" in data_cfg:
            csv_paths.append(str(resolve_repo_path(data_cfg["test_path"], PROJECT_ROOT)))

        df = loader.load(*csv_paths)

        if args.max_samples and len(df) > args.max_samples:
            print(f"  Limiting to {args.max_samples} samples ...")
            df = df.sample(n=args.max_samples, random_state=42).reset_index(drop=True)

        X, y, feature_names = loader.preprocess(df)

    # ── 2. Feature Selection ─────────────────────────────────
    print("\n[STEP 2] PCA Feature Selection ...")
    from citadel.data.feature_selector import PCAFeatureSelector

    feat_sel = PCAFeatureSelector(
        variance_threshold=fs_cfg["variance_threshold"],
        top_k=fs_cfg["top_k"],
    )

    X_benign = X[y == 0]
    feat_sel.fit(X_benign, feature_names)
    X_filtered = feat_sel.transform(X)
    selected_names = feat_sel.selected_features_

    print(f"  Selected features: {selected_names[:10]}{'...' if len(selected_names)>10 else ''}")

    # ── 3. Tabular → Image ───────────────────────────────────
    print("\n[STEP 3] Tabular-to-Image Mapping ...")
    from citadel.data.tabular_to_image import TabularToImageMapper

    img_mapper = TabularToImageMapper(img_size=img_cfg["img_size"])

    # Fit on benign filtered data (use subset for t-SNE speed)
    X_benign_filt = feat_sel.transform(X_benign)
    fit_subset = X_benign_filt[:min(5000, len(X_benign_filt))]
    img_mapper.fit(fit_subset)

    # ── 4. Create Concepts ───────────────────────────────────
    print("\n[STEP 4] Creating Continual Learning Concepts ...")
    from citadel.cl.concept_creator import ConceptCreator

    concept_creator = ConceptCreator(
        n_concepts=cl_cfg["n_concepts"],
        random_state=cfg["hardware"]["seed"],
    )
    tasks = concept_creator.create(X_filtered, y)

    # ── 5. Initialize Models ─────────────────────────────────
    print("\n[STEP 5] Initializing MAE + LOF ...")
    from citadel.models.mae import MaskedAutoencoder
    from citadel.models.novelty_detector import LOFNoveltyDetector

    mae = MaskedAutoencoder(
        img_size=img_cfg["img_size"],
        latent_dim=mae_cfg["latent_dim"],
        mask_ratio=mae_cfg["mask_ratio"],
    )
    # Build the model with a dummy forward pass
    dummy = np.zeros((1, img_cfg["img_size"], img_cfg["img_size"], 1),
                     dtype=np.float32)
    mae(dummy)

    detector = LOFNoveltyDetector(
        n_neighbors=lof_cfg["n_neighbors"],
        contamination=lof_cfg["contamination"],
    )

    # ── 6. Initialize Memory ─────────────────────────────────
    from citadel.cl.memory_manager import MemoryManager
    from citadel.cl.hierarchical_memory import HierarchicalMemory

    mem_mgr = MemoryManager(
        capacity=cl_cfg["memory_capacity"],
        quota=cl_cfg["quota"],
        n_bins=cl_cfg["n_bins"],
    )
    hier_mem = HierarchicalMemory(
        capacity=cl_cfg["memory_capacity"],
        L_max=cl_cfg["L_max"],
        lam=cl_cfg["lambda"],
        gamma=cl_cfg["gamma"],
    )

    # ── 7. Run Pipeline ──────────────────────────────────────
    print("\n[STEP 6] Running CITADEL Pipeline ...")
    from citadel.training.pipeline import CITADELPipeline

    pipeline = CITADELPipeline(
        mae=mae, detector=detector, memory_mgr=mem_mgr,
        hier_mem=hier_mem, img_mapper=img_mapper,
        feature_sel=feat_sel, n_tasks=cl_cfg["n_concepts"],
        config=cfg,
    )

    t_start = time.time()
    R, metrics_log = pipeline.run(tasks, output_dir=output_dir)
    total_time = time.time() - t_start

    # ── 8. Compute CL Metrics ────────────────────────────────
    print("\n[STEP 7] Computing CL Metrics ...")
    from citadel.evaluation.metrics import CLMetrics

    cl_metrics = CLMetrics(R)
    report = cl_metrics.report()

    print("\n" + "=" * 65)
    print("  RESULTS")
    print("=" * 65)
    print(f"\n  Result Matrix R:")
    for i in range(R.shape[0]):
        row = "  ".join(f"{R[i,j]:.4f}" for j in range(R.shape[1]))
        print(f"    [{row}]")
    print(f"\n  {cl_metrics}")
    print(f"\n  Total time: {total_time:.1f}s")

    # ── 9. Generate Visualizations ───────────────────────────
    print("\n[STEP 8] Generating Visualizations ...")
    from citadel.visualization.plots import generate_all_plots

    # Rebuild test sets for visualization
    task_tests = []
    for i, (b_idx, a_idx, X_b, X_a) in enumerate(tasks):
        n_train = int(len(X_b) * 0.7)
        X_b_test = X_b[n_train:]
        n_test_attack = min(len(X_a), len(X_b_test) * 2)
        X_test = np.vstack([X_b_test, X_a[:n_test_attack]])
        y_test = np.concatenate([np.zeros(len(X_b_test)),
                                 np.ones(n_test_attack)])
        task_tests.append((X_test, y_test))

    generate_all_plots(
        pipeline=pipeline,
        feature_sel=feat_sel,
        feature_names=feature_names,
        task_tests=task_tests,
        cl_metrics=report,
        output_dir=output_dir,
    )

    # ── 10. Save final summary ───────────────────────────────
    summary = {
        "metrics": report,
        "total_time_seconds": round(total_time, 1),
        "n_tasks": cl_cfg["n_concepts"],
        "n_features_selected": len(selected_names),
        "result_matrix": R.tolist(),
        "config": cfg,
    }
    summary_dir = cfg.get("output", {}).get("results_dir", os.path.join(output_dir, "reports"))
    os.makedirs(summary_dir, exist_ok=True)
    summary_path = os.path.join(summary_dir, "summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"\n  Summary saved: {summary_path}")

    print("\n" + "=" * 65)
    print("  CITADEL experiment complete!")
    print("=" * 65)


if __name__ == "__main__":
    main()
