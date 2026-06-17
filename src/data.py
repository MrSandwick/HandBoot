"""
Shared data loading and splitting used by both KNN and MLP training.

Both train.py and train_mlp.py call these functions with the same arguments
so both models always see an identical data split.
"""

import csv
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "gestures.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 42


def load_dataset(csv_path=DATA_PATH):
    """Read gestures.csv → (X: float32 array shape (N,42), y: string array shape (N,))."""
    if not os.path.exists(csv_path):
        sys.exit(
            f"ERROR: {csv_path} not found.\n"
            "Run Phase 2 (python -m src.collector) to collect training data first."
        )

    labels, rows = [], []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["label"])
            rows.append([float(row[f"f{i}"]) for i in range(42)])

    if not rows:
        sys.exit(f"ERROR: {csv_path} is empty. Collect some samples first.")

    return np.array(rows, dtype=np.float32), np.array(labels)


def make_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    """Stratified train/test split. Returns (X_train, X_test, y_train, y_test)."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
