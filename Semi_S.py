"""
Basic semi-supervised learning example for the UNSW-NB15 dataset.

The script hides most training labels, treats them as unlabeled data, and uses
scikit-learn's SelfTrainingClassifier to pseudo-label confident examples.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.model_selection import train_test_split


TRAIN_CSV = "IDS-UNSW_NB/UNSW_NB15_training-set.csv"
TEST_CSV = "IDS-UNSW_NB/UNSW_NB15_testing-set.csv"
TARGET_COLUMN = "label"
DROP_COLUMNS = ["id", "attack_cat"]
LABELED_FRACTION = 0.1
MAX_ROWS = 20000
THRESHOLD = 0.8


max_rows = None if MAX_ROWS == 0 else MAX_ROWS

train_df = pd.read_csv(TRAIN_CSV)
test_df = pd.read_csv(TEST_CSV)

if max_rows is not None and len(train_df) > max_rows:
    _, train_df = train_test_split(
        train_df,
        test_size=max_rows,
        stratify=train_df[TARGET_COLUMN],
        random_state=42,
    )

if max_rows is not None and len(test_df) > max_rows:
    _, test_df = train_test_split(
        test_df,
        test_size=max_rows,
        stratify=test_df[TARGET_COLUMN],
        random_state=42,
    )

x_train = train_df.drop(columns=[TARGET_COLUMN, *DROP_COLUMNS], errors="ignore")
y_train = train_df[TARGET_COLUMN]
x_test = test_df.drop(columns=[TARGET_COLUMN, *DROP_COLUMNS], errors="ignore")
y_test = test_df[TARGET_COLUMN]

categorical_columns = x_train.select_dtypes(include=["object", "category"]).columns
numeric_columns = x_train.select_dtypes(exclude=["object", "category"]).columns

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_columns),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_columns),
    ]
)

classifier = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=1,
    class_weight="balanced",
)

model = Pipeline(
    steps=[
        ("preprocess", preprocessor),
        (
            "self_training",
            SelfTrainingClassifier(
                estimator=classifier,
                threshold=THRESHOLD,
                verbose=True,
            ),
        ),
    ]
)

rng = np.random.default_rng(42)
y_semi_supervised = np.full(shape=len(y_train), fill_value=-1, dtype=int)
labeled_count = max(1, int(len(y_train) * LABELED_FRACTION))
labeled_indices = rng.choice(len(y_train), size=labeled_count, replace=False)
y_semi_supervised[labeled_indices] = y_train.to_numpy()[labeled_indices]

model.fit(x_train, y_semi_supervised)

predictions = model.predict(x_test)

accuracy = accuracy_score(y_test, predictions)

print(f"Training rows: {len(x_train)}")
print(f"Testing rows: {len(x_test)}")
print(f"Labeled training rows: {(y_semi_supervised != -1).sum()}")
print(f"Unlabeled training rows: {(y_semi_supervised == -1).sum()}")
print(f"Accuracy: {accuracy:.4f}")
print("\nClassification report:")
print(classification_report(y_test, predictions, target_names=["Normal", "Attack"]))
