"""
CITADEL Data Loader
===================
Ingests raw network intrusion tabular data, handles preprocessing,
normalization, and train/test splitting.

Supports any CSV dataset with a binary label column.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

from shared.preprocessing import load_benchmark_split


class IntrusionDataLoader:
    """Load, preprocess, normalize, and split IoT intrusion datasets.

    Parameters
    ----------
    label_col : str
        Name of the binary label column (0=benign, 1=attack).
    drop_cols : list[str]
        Columns to drop before preprocessing (IDs, categoricals, etc.).
    """

    def __init__(self, label_col: str = "label",
                 drop_cols: list = None):
        self.label_col = label_col
        self.drop_cols = drop_cols or []
        self.scaler = MinMaxScaler()
        self.feature_names_ = None

    def load(self, *csv_paths: str) -> pd.DataFrame:
        """Load and concatenate one or more CSV files into a single DataFrame.

        Parameters
        ----------
        *csv_paths : str
            Paths to CSV files.

        Returns
        -------
        pd.DataFrame
            Combined, cleaned DataFrame with inf/NaN removed.
        """
        frames = []
        for path in csv_paths:
            print(f"  [DataLoader] Loading {path} ...")
            df = pd.read_csv(path)
            frames.append(df)

        combined = pd.concat(frames, ignore_index=True)

        # Clean infinities and NaN
        combined = combined.replace([np.inf, -np.inf], np.nan).dropna()
        print(f"  [DataLoader] Combined shape after cleaning: {combined.shape}")
        return combined

    def load_benchmark(
        self,
        dataset_name: str,
        dataset_root: str | None = None,
        random_state: int = 42,
    ):
        """Load a supported benchmark preset as prepared train/test arrays."""
        split = load_benchmark_split(
            dataset_name,
            dataset_root=dataset_root,
            random_state=random_state,
        )
        X = np.vstack([split.X_train, split.X_test])
        y = np.concatenate([split.y_train, split.y_test]).astype(int)
        self.feature_names_ = split.feature_names
        print(
            f"  [DataLoader] {dataset_name} preset: "
            f"train={split.X_train.shape}, test={split.X_test.shape}, "
            f"features={len(split.feature_names)}"
        )
        return X, y, split.feature_names

    def preprocess(self, df: pd.DataFrame):
        """Separate features and labels, drop unwanted columns, normalize.

        Parameters
        ----------
        df : pd.DataFrame
            Raw DataFrame containing features and labels.

        Returns
        -------
        X_scaled : np.ndarray
            Min-Max normalized feature matrix (N, d).
        y : np.ndarray
            Binary labels (0=benign, 1=attack).
        feature_names : list[str]
            Names of the retained feature columns.
        """
        # Extract labels
        labels = df[self.label_col]
        if labels.dtype == object:
            y = (labels.astype(str).str.strip().str.upper() != "BENIGN").astype(int).values
        else:
            y = labels.values.astype(int)

        # Drop label and unwanted columns
        cols_to_drop = [c for c in self.drop_cols + [self.label_col]
                        if c in df.columns]
        X = df.drop(columns=cols_to_drop)

        # Keep numeric columns and encode simple categoricals when present
        X = pd.get_dummies(X, drop_first=False)
        X = X.select_dtypes(include=[np.number, "bool"])
        self.feature_names_ = list(X.columns)

        # Min-Max normalize
        X_scaled = self.scaler.fit_transform(X.values)

        print(f"  [DataLoader] Features: {len(self.feature_names_)}, "
              f"Samples: {len(y)}, "
              f"Benign: {(y == 0).sum()}, Attack: {(y == 1).sum()}")
        return X_scaled, y, self.feature_names_

    def split(self, X: np.ndarray, y: np.ndarray,
              test_size: float = 0.3, random_state: int = 42):
        """Stratified train/test split.

        Returns
        -------
        X_train, X_test, y_train, y_test : np.ndarray
        """
        return train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=random_state,
        )
