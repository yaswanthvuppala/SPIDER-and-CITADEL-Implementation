import pandas as pd
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.model_selection import train_test_split
import os

from shared.preprocessing import load_benchmark_split

class NIDDataModule:
    DATASET_CONFIGS = {
        "KDDCUP99":   {"n_tasks": 5,  "features": 38,  "scaler": "standard"},
        "NSL-KDD":    {"n_tasks": 5,  "features": 38,  "scaler": "standard"},
        "CICIDS2017": {"n_tasks": 10, "features": 70,  "scaler": "minmax"},
        "CICIDS2018": {"n_tasks": 10, "features": 70,  "scaler": "minmax"},
        "UNSW-NB15":  {"n_tasks": 9,  "features": 202, "scaler": "minmax"},
        "AnoShift":   {"n_tasks": 10, "features": 18,  "scaler": "standard"},
    }

    def __init__(self, dataset_name: str, labeled_ratio: float = 0.20,
                 val_ratio: float = 0.05, test_ratio: float = 0.25, seed: int = 42):
        self._dataset_name = dataset_name
        self.config = self.DATASET_CONFIGS[dataset_name]
        self.labeled_ratio = labeled_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.seed = seed

    def load_and_preprocess(self, csv_path: str):
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"Dataset not found at {csv_path}. Provide valid file or use --mock_data")
            
        df = pd.read_csv(csv_path)
        
        # Drop non-numeric identifier / category columns common in NID datasets
        drop_cols = [c for c in ["id", "attack_cat", "Attack_cat", "attack_category"] if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        
        # Binary encode: 0=benign, 1=attack
        if "label" in df.columns:
            col = df["label"]
            if col.dtype == object:
                # String labels (CICIDS-style): "BENIGN" vs attack names
                df["binary_label"] = (col != "BENIGN").astype(np.float32)
            else:
                # Numeric labels (UNSW-NB15-style): 0=normal, 1=attack
                df["binary_label"] = col.astype(np.float32)
            df = df.drop(columns=["label"])
        elif "Label" in df.columns:
            col = df["Label"]
            if col.dtype == object:
                df["binary_label"] = (col != "BENIGN").astype(np.float32)
            else:
                df["binary_label"] = col.astype(np.float32)
            df = df.drop(columns=["Label"])
        elif "Class" in df.columns:
            df["binary_label"] = df["Class"].astype(np.float32)
            df = df.drop(columns=["Class"])
        else:
            raise ValueError(f"No recognized label column found. Columns: {list(df.columns)}")
        
        # One-hot encode remaining object/category columns
        obj_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        if "binary_label" in obj_cols:
            obj_cols.remove("binary_label")
        if obj_cols:
            df = pd.get_dummies(df, columns=obj_cols, drop_first=True)
        
        # Replace inf/nan with 0
        df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
            
        # Drop zero-variance columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        std = df[numeric_cols].std()
        keep = std[std > 0].index.tolist()
        if "binary_label" not in keep:
            keep.append("binary_label")
        df = df[keep]

        X = df.drop("binary_label", axis=1).values.astype(np.float32)
        y = df["binary_label"].values.astype(np.float32)

        Scaler = StandardScaler if self.config["scaler"] == "standard" else MinMaxScaler
        X = Scaler().fit_transform(X)
        
        # Update feature count to match actual data
        self.config["features"] = X.shape[1]
        
        return X, y

    def load_benchmark(self, dataset_root: str | None = None):
        split = load_benchmark_split(
            self._dataset_name,
            dataset_root=dataset_root,
            random_state=self.seed,
        )
        self.config["features"] = split.X_train.shape[1]
        return split

    def generate_mock_data(self, samples=10000):
        print(f"Generating mock data for {self.config['n_tasks']} tasks...")
        rng = np.random.default_rng(self.seed)
        X = rng.standard_normal((samples, self.config["features"])).astype(np.float32)
        y = rng.choice([0.0, 1.0], size=(samples,), p=[0.8, 0.2]).astype(np.float32)
        return X, y

    def create_tasks(self, X: np.ndarray, y: np.ndarray) -> list[dict]:
        n_tasks = self.config["n_tasks"]
        rng = np.random.default_rng(self.seed)
        indices = rng.permutation(len(X))
        task_splits = np.array_split(indices, n_tasks)
        tasks = []

        for i, idx in enumerate(task_splits):
            X_t, y_t = X[idx], y[idx]

            X_tr, X_te, y_tr, y_te = self._safe_train_test_split(
                X_t, y_t, test_size=self.test_ratio,
                random_state=self.seed,
            )
            X_tr, X_val, y_tr, y_val = self._safe_train_test_split(
                X_tr, y_tr,
                test_size=self.val_ratio / (1 - self.test_ratio),
                random_state=self.seed,
            )
            
            # stratify labeled/unlabeled split based on y_tr
            X_l, X_u, y_l, _ = self._safe_train_test_split(
                X_tr, y_tr, train_size=self.labeled_ratio,
                random_state=self.seed,
            )

            # Build tf.data.Dataset for test evaluation
            test_ds = (tf.data.Dataset
                       .from_tensor_slices((X_te, y_te))
                       .batch(512)
                       .prefetch(tf.data.AUTOTUNE))

            tasks.append({
                "task_id":     i,
                "X_labeled":   X_l,
                "y_labeled":   y_l,
                "X_unlabeled": X_u,
                "X_val":       X_val,
                "y_val":       y_val,
                "test_ds":     test_ds,
                "X_test":      X_te,
                "y_test":      y_te,
                "cir":         float((y_l == 0).sum()) / max(float((y_l == 1).sum()), 1.0),
            })
        return tasks

    def create_tasks_from_split(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
    ) -> list[dict]:
        tasks = self.create_tasks(X_train, y_train)
        rng = np.random.default_rng(self.seed)
        test_indices = rng.permutation(len(X_test))
        test_splits = np.array_split(test_indices, len(tasks))
        for task, idx in zip(tasks, test_splits):
            task["X_test"] = X_test[idx]
            task["y_test"] = y_test[idx]
            task["test_ds"] = (
                tf.data.Dataset
                .from_tensor_slices((X_test[idx], y_test[idx]))
                .batch(512)
                .prefetch(tf.data.AUTOTUNE)
            )
        return tasks

    @staticmethod
    def _safe_train_test_split(X, y, **kwargs):
        y_arr = np.asarray(y)
        _, counts = np.unique(y_arr, return_counts=True)
        stratify = y_arr if len(counts) > 1 and int(counts.min()) >= 2 else None
        try:
            return train_test_split(X, y, stratify=stratify, **kwargs)
        except ValueError:
            return train_test_split(X, y, stratify=None, **kwargs)
