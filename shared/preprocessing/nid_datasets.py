"""Dataset presets for network intrusion detection benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from shared.utils.paths import repo_root


KDDCUP99_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "label",
]


@dataclass
class BenchmarkSplit:
    """Prepared train/test arrays for a benchmark dataset."""

    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    label_names_train: np.ndarray | None = None
    label_names_test: np.ndarray | None = None


def load_benchmark_split(
    dataset_name: str,
    dataset_root: str | Path | None = None,
    random_state: int = 42,
) -> BenchmarkSplit:
    """Load a supported benchmark with its reproducible preset split."""
    name = _canonical_name(dataset_name)
    root = Path(dataset_root) if dataset_root is not None else repo_root() / "datasets"
    root = root.expanduser().resolve()

    if name == "KDDCUP99":
        return _load_kddcup99(root / "KDDCUP99")
    if name == "CICIDS2017":
        return _load_cicids2017(root / "CICIDS2017", random_state=random_state)
    raise ValueError(f"Unsupported benchmark preset: {dataset_name}")


def prepare_tabular_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    label_col: str,
    scaler: str = "minmax",
    benign_label: str = "BENIGN",
) -> BenchmarkSplit:
    """Prepare already-split train/test dataframes into aligned numeric arrays."""
    train_df = _clean_columns(train_df)
    test_df = _clean_columns(test_df)
    if label_col not in train_df.columns or label_col not in test_df.columns:
        raise ValueError(f"Label column '{label_col}' must exist in both splits")

    y_train, labels_train = _binary_labels(train_df[label_col], benign_label=benign_label)
    y_test, labels_test = _binary_labels(test_df[label_col], benign_label=benign_label)
    X_train_df = train_df.drop(columns=[label_col])
    X_test_df = test_df.drop(columns=[label_col])
    return _align_scale_split(
        X_train_df,
        X_test_df,
        y_train,
        y_test,
        scaler=scaler,
        label_names_train=labels_train,
        label_names_test=labels_test,
    )


def _load_kddcup99(root: Path) -> BenchmarkSplit:
    train_path = root / "kddcup.data_10_percent" / "kddcup.data_10_percent"
    test_path = root / "corrected" / "corrected"
    if not train_path.exists():
        raise FileNotFoundError(f"KDDCUP99 training file not found: {train_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"KDDCUP99 corrected test file not found: {test_path}")

    train_df = pd.read_csv(train_path, names=KDDCUP99_COLUMNS, header=None)
    test_df = pd.read_csv(test_path, names=KDDCUP99_COLUMNS, header=None)
    return prepare_tabular_split(
        train_df,
        test_df,
        label_col="label",
        scaler="standard",
        benign_label="normal.",
    )


def _load_cicids2017(root: Path, random_state: int) -> BenchmarkSplit:
    if not root.exists():
        raise FileNotFoundError(f"CICIDS2017 directory not found: {root}")
    csv_paths = sorted(root.rglob("*.csv"))
    if not csv_paths:
        raise FileNotFoundError(f"No CICIDS2017 CSV files found under {root}")

    train_frames: list[pd.DataFrame] = []
    test_frames: list[pd.DataFrame] = []
    for csv_path in csv_paths:
        df = _clean_columns(pd.read_csv(csv_path))
        if "Label" not in df.columns:
            raise ValueError(f"CICIDS2017 file has no Label column: {csv_path}")
        train_df, test_df = _split_single_cic_file(df, random_state=random_state)
        train_frames.append(train_df)
        test_frames.append(test_df)

    train_all = pd.concat(train_frames, ignore_index=True)
    test_all = pd.concat(test_frames, ignore_index=True)
    return prepare_tabular_split(
        train_all,
        test_all,
        label_col="Label",
        scaler="minmax",
        benign_label="BENIGN",
    )


def _split_single_cic_file(
    df: pd.DataFrame,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = df["Label"].astype(str)
    counts = labels.value_counts()
    stratify = labels if len(counts) > 1 and int(counts.min()) >= 2 else None
    return train_test_split(
        df,
        test_size=0.20,
        random_state=random_state,
        stratify=stratify,
    )


def _align_scale_split(
    X_train_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    scaler: str,
    label_names_train: np.ndarray | None = None,
    label_names_test: np.ndarray | None = None,
) -> BenchmarkSplit:
    X_train_df = _numeric_features(X_train_df)
    X_test_df = _numeric_features(X_test_df)
    X_train_df, X_test_df = X_train_df.align(X_test_df, join="outer", axis=1, fill_value=0)

    non_constant = X_train_df.columns[X_train_df.nunique(dropna=False) > 1].tolist()
    if not non_constant:
        raise ValueError("No non-constant numeric features remain after preprocessing")
    X_train_df = X_train_df[non_constant]
    X_test_df = X_test_df[non_constant]

    scaler_obj = StandardScaler() if scaler == "standard" else MinMaxScaler()
    X_train = scaler_obj.fit_transform(X_train_df.values).astype(np.float32)
    X_test = scaler_obj.transform(X_test_df.values).astype(np.float32)

    return BenchmarkSplit(
        X_train=X_train,
        y_train=y_train.astype(np.float32),
        X_test=X_test,
        y_test=y_test.astype(np.float32),
        feature_names=list(X_train_df.columns),
        label_names_train=label_names_train,
        label_names_test=label_names_test,
    )


def _numeric_features(df: pd.DataFrame) -> pd.DataFrame:
    df = _clean_columns(df)
    df = pd.get_dummies(df, drop_first=False)
    df = df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return df.select_dtypes(include=[np.number, "bool"]).astype(np.float32)


def _binary_labels(labels: pd.Series, benign_label: str) -> tuple[np.ndarray, np.ndarray]:
    cleaned = labels.astype(str).str.strip()
    benign = benign_label.strip()
    if benign.upper() == "BENIGN":
        y = (cleaned.str.upper() != "BENIGN").astype(np.float32).to_numpy()
    else:
        y = (cleaned != benign).astype(np.float32).to_numpy()
    return y, cleaned.to_numpy()


def _clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df


def _canonical_name(dataset_name: str) -> str:
    return dataset_name.replace("-", "").replace("_", "").upper()
