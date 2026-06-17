"""
Dynamic gesture dataset loader.

Shared by train_lstm.py and any future dynamic-gesture scripts.
Reuses make_split from data.py so the train/test partition logic
stays in one place.
"""

import os
import sys

import numpy as np

from src.config import DYNAMIC_GESTURE_LABELS, SEQUENCE_LENGTH
from src.data import make_split  # stratified 80/20 split, random_state=42

DYNAMIC_DATA_DIR = os.path.join("data", "dynamic")


def load_dynamic_dataset(data_dir: str = DYNAMIC_DATA_DIR):
    """
    Load all .npy sequence files from data_dir/<label>/*.npy.

    Returns
    -------
    X : np.ndarray, shape (N, SEQUENCE_LENGTH, 42), float32
    y : np.ndarray, shape (N,), str
    """
    samples: list[np.ndarray] = []
    labels: list[str] = []

    for label in DYNAMIC_GESTURE_LABELS:
        label_dir = os.path.join(data_dir, label)
        if not os.path.isdir(label_dir):
            continue
        files = sorted(f for f in os.listdir(label_dir) if f.endswith(".npy"))
        for fname in files:
            path = os.path.join(label_dir, fname)
            seq = np.load(path)
            if seq.shape != (SEQUENCE_LENGTH, 42):
                print(f"[dynamic_data] Skipping {path}: shape {seq.shape} "
                      f"(expected ({SEQUENCE_LENGTH}, 42))")
                continue
            samples.append(seq)
            labels.append(label)

    if not samples:
        sys.exit(
            f"ERROR: no valid dynamic samples found in {data_dir}.\n"
            "Run python -m src.dynamic_collector to collect data first."
        )

    X = np.array(samples, dtype=np.float32)   # (N, SEQUENCE_LENGTH, 42)
    y = np.array(labels)                        # (N,) str
    return X, y


def check_class_counts(y: np.ndarray, min_samples: int = 5) -> None:
    """Print per-class counts and exit if any class is too sparse to split."""
    print("Dynamic samples per gesture:")
    counts = {lbl: int((y == lbl).sum()) for lbl in DYNAMIC_GESTURE_LABELS}
    for lbl in DYNAMIC_GESTURE_LABELS:
        n = counts.get(lbl, 0)
        print(f"  {lbl:14s}  {n:4d}  {'█' * n}")
    print()
    sparse = [lbl for lbl, n in counts.items() if n < min_samples]
    if sparse:
        sys.exit(
            f"ERROR: these classes have fewer than {min_samples} samples: {sparse}\n"
            "Collect more data before training."
        )
