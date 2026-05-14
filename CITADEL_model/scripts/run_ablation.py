"""
CITADEL — Ablation Study Runner
==================================
Systematic ablation experiments for research evaluation.

Supports:
  - No memory (current task only)
  - No hierarchical memory (flat buffer)
  - No drift detection (always update)
  - Varying mask ratios
  - Varying latent dims
  - Varying n_concepts

Usage:
    python -m citadel.experiments.run_ablation
    python -m citadel.experiments.run_ablation --ablation mask_ratio
    python -m citadel.experiments.run_ablation --max-samples 5000
"""

import os
import sys
import json
import copy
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

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
from shared.configs.yaml import load_yaml
from shared.trainers.tensorflow import configure_tensorflow_runtime
from shared.utils.paths import resolve_repo_path


def load_config(path):
    return load_yaml(path)


def setup_hw(cfg):
    configure_tensorflow_runtime(cfg)


def run_single(cfg, max_samples, label):
    """Run a single CITADEL experiment with given config."""
    from citadel.data.loader import IntrusionDataLoader
    from citadel.data.feature_selector import PCAFeatureSelector
    from citadel.data.tabular_to_image import TabularToImageMapper
    from citadel.cl.concept_creator import ConceptCreator
    from citadel.models.mae import MaskedAutoencoder
    from citadel.models.novelty_detector import LOFNoveltyDetector
    from citadel.cl.memory_manager import MemoryManager
    from citadel.cl.hierarchical_memory import HierarchicalMemory
    from citadel.training.pipeline import CITADELPipeline
    from citadel.evaluation.metrics import CLMetrics

    data_cfg = cfg["data"]
    fs_cfg = cfg["feature_selection"]
    img_cfg = cfg["tabular_to_image"]
    mae_cfg = cfg["mae"]
    lof_cfg = cfg["lof"]
    cl_cfg = cfg["continual_learning"]

    # Load
    loader = IntrusionDataLoader(
        label_col=data_cfg["label_col"],
        drop_cols=data_cfg.get("drop_cols", []))
    csv_paths = [
        str(resolve_repo_path(data_cfg[k], PROJECT_ROOT))
        for k in ["train_path", "test_path"]
        if k in data_cfg
    ]
    df = loader.load(*csv_paths)
    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)
    X, y, feat_names = loader.preprocess(df)

    # Feature selection
    feat_sel = PCAFeatureSelector(
        variance_threshold=fs_cfg["variance_threshold"],
        top_k=fs_cfg["top_k"])
    feat_sel.fit(X[y == 0], feat_names)
    X_f = feat_sel.transform(X)

    # Image mapping
    img_mapper = TabularToImageMapper(img_size=img_cfg["img_size"])
    X_benign_f = feat_sel.transform(X[y == 0])
    img_mapper.fit(X_benign_f[:min(5000, len(X_benign_f))])

    # Concepts
    cc = ConceptCreator(n_concepts=cl_cfg["n_concepts"],
                        random_state=cfg["hardware"]["seed"])
    tasks = cc.create(X_f, y)

    # Models
    mae = MaskedAutoencoder(
        img_size=img_cfg["img_size"],
        latent_dim=mae_cfg["latent_dim"],
        mask_ratio=mae_cfg["mask_ratio"])
    dummy = np.zeros((1, img_cfg["img_size"], img_cfg["img_size"], 1),
                     dtype=np.float32)
    mae(dummy)

    det = LOFNoveltyDetector(n_neighbors=lof_cfg["n_neighbors"],
                             contamination=lof_cfg["contamination"])

    # Memory
    mem = MemoryManager(capacity=cl_cfg["memory_capacity"],
                        quota=cl_cfg["quota"], n_bins=cl_cfg["n_bins"])
    hier = HierarchicalMemory(capacity=cl_cfg["memory_capacity"],
                              L_max=cl_cfg["L_max"],
                              lam=cl_cfg["lambda"],
                              gamma=cl_cfg["gamma"])

    # Pipeline
    pipe = CITADELPipeline(mae=mae, detector=det, memory_mgr=mem,
                           hier_mem=hier, img_mapper=img_mapper,
                           feature_sel=feat_sel,
                           n_tasks=cl_cfg["n_concepts"], config=cfg)

    t0 = time.time()
    run_dir = PROJECT_ROOT / "outputs" / "ablation" / label
    cfg.setdefault("output", {})
    cfg["output"]["checkpoints_dir"] = str(run_dir / "checkpoints")
    cfg["output"]["results_dir"] = str(run_dir / "reports")
    R, _ = pipe.run(tasks, output_dir=str(run_dir))
    elapsed = time.time() - t0

    metrics = CLMetrics(R).report()
    metrics["time_seconds"] = round(elapsed, 1)
    return metrics, R


# ── Ablation definitions ─────────────────────────────────────
ABLATIONS = {
    "mask_ratio": {
        "desc": "Varying MAE mask ratios",
        "param_path": ["mae", "mask_ratio"],
        "values": [0.25, 0.50, 0.75, 0.90],
    },
    "latent_dim": {
        "desc": "Varying MAE latent dimensions",
        "param_path": ["mae", "latent_dim"],
        "values": [32, 64, 128],
    },
    "n_concepts": {
        "desc": "Varying number of CL concepts",
        "param_path": ["continual_learning", "n_concepts"],
        "values": [3, 5, 7],
    },
    "no_memory": {
        "desc": "No replay memory (current task only)",
        "param_path": ["continual_learning", "memory_capacity"],
        "values": [0],
    },
    "memory_size": {
        "desc": "Varying memory capacity",
        "param_path": ["continual_learning", "memory_capacity"],
        "values": [1000, 3000, 5000, 8000],
    },
}


def main():
    parser = argparse.ArgumentParser(description="CITADEL Ablation Studies")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--ablation", default="all",
                        choices=list(ABLATIONS.keys()) + ["all"])
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    base_cfg = load_config(args.config)
    for key in ["base_dir", "checkpoints_dir", "results_dir", "plots_dir", "logs_dir"]:
        if key in base_cfg.get("output", {}):
            base_cfg["output"][key] = str(resolve_repo_path(base_cfg["output"][key], PROJECT_ROOT))
    setup_hw(base_cfg)

    ablations_to_run = (list(ABLATIONS.keys()) if args.ablation == "all"
                        else [args.ablation])

    all_results = {}
    ablation_dir = PROJECT_ROOT / "outputs" / "ablation"
    os.makedirs(ablation_dir, exist_ok=True)

    for abl_name in ablations_to_run:
        abl = ABLATIONS[abl_name]
        print(f"\n{'#'*65}")
        print(f"  ABLATION: {abl['desc']}")
        print(f"{'#'*65}")

        abl_results = {}
        for val in abl["values"]:
            label = f"{abl_name}_{val}"
            print(f"\n  >>> {abl_name} = {val}")

            cfg = copy.deepcopy(base_cfg)
            # Set the parameter
            keys = abl["param_path"]
            obj = cfg
            for k in keys[:-1]:
                obj = obj[k]
            obj[keys[-1]] = val

            try:
                metrics, R = run_single(cfg, args.max_samples, label)
                abl_results[str(val)] = metrics
                print(f"  <<< Results: {metrics}")
            except Exception as e:
                print(f"  <<< ERROR: {e}")
                abl_results[str(val)] = {"error": str(e)}

        all_results[abl_name] = {
            "description": abl["desc"],
            "results": abl_results,
        }

    # Save all ablation results
    out_path = ablation_dir / "ablation_results.json"
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  All ablation results saved: {out_path}")

    # Print comparison table
    print(f"\n{'='*65}")
    print("  ABLATION SUMMARY")
    print(f"{'='*65}")
    for name, data in all_results.items():
        print(f"\n  {data['description']}:")
        print(f"  {'Value':>10} | {'LL_PR_AUC':>10} | {'BWT':>10} | {'FWT':>10} | {'Time':>8}")
        print(f"  {'-'*55}")
        for val, m in data["results"].items():
            if "error" not in m:
                print(f"  {val:>10} | {m['LL_PR_AUC']:>10.4f} | "
                      f"{m['BWT']:>10.4f} | {m['FWT']:>10.4f} | "
                      f"{m['time_seconds']:>7.1f}s")
            else:
                print(f"  {val:>10} | ERROR: {m['error'][:40]}")


if __name__ == "__main__":
    main()
