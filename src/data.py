# Shared data loading and splitting for KNN and MLP training.
# Both train.py and train_mlp.py use these so both see an identical split.

import csv
import os
import sys

import numpy as np
from sklearn.model_selection import train_test_split

DATA_PATH = os.path.join("data", "gestures.csv")
TEST_SIZE = 0.2
RANDOM_STATE = 42


# Read gestures.csv and return (X float32 (N,42), y string (N,)).
def load_dataset(csv_path=DATA_PATH):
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


# Stratified train/test split. Returns (X_train, X_test, y_train, y_test).
def make_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
