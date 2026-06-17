"""
Phase 3 — Train the gesture classifier and evaluate it.

Run: python -m src.train

What it does:
  1. Loads data/gestures.csv (produced by collector.py).
  2. Splits the data 80/20 train/test with stratification.
  3. Trains a KNN classifier inside a scikit-learn Pipeline.
  4. Prints per-class accuracy, precision, recall, and F1.
  5. Saves a confusion matrix figure to outputs/confusion_matrix.png.
  6. Saves the trained pipeline to models/classifier.pkl.

WHY KNN?
--------
K-Nearest Neighbors is the most interpretable classifier for this problem.
At prediction time it literally finds the K training samples whose feature
vectors are closest (in Euclidean distance) to the new sample and takes a
majority vote. There is no black-box transform — you can always ask "which
stored examples did this prediction come from?" That makes it easy to defend
in a presentation and easy to debug (wrong prediction → look at the neighbors).

KNN has no training phase (it memorises the data), so it's fast to iterate:
collect more samples, re-run this script, done.

WHY StandardScaler INSIDE THE PIPELINE?
----------------------------------------
Our feature vector is already position- and scale-invariant (from features.py),
but individual features still span different value ranges depending on the
gesture. StandardScaler shifts each feature to zero mean and unit variance,
which puts all 42 dimensions on the same footing for KNN's Euclidean distance.
Without scaling, a feature with larger variance would dominate the distance
calculation unfairly.

Wrapping it in a Pipeline ensures the scaler is fit ONLY on the training set
and then applied to the test set — preventing data leakage.

WHY STRATIFIED SPLIT?
----------------------
train_test_split with stratify=y preserves the class proportions in both
halves. Without it, a gesture with few samples might end up entirely in the
training set, making evaluation impossible for that class.
"""

import csv
import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import GESTURE_LABELS

DATA_PATH = os.path.join("data", "gestures.csv")
MODEL_OUT = os.path.join("models", "classifier.pkl")
CM_OUT = os.path.join("outputs", "confusion_matrix.png")

# KNN hyper-parameters — easy to tune here without touching any other file
K_NEIGHBORS = 5
DISTANCE_METRIC = "euclidean"

# Minimum samples per gesture before we'll attempt training.
# KNN with K=5 needs at least K+1 samples in the training split per class.
MIN_SAMPLES_PER_CLASS = 10


def _load_data():
    """Read gestures.csv → (X: float32 array, y: string array)."""
    if not os.path.exists(DATA_PATH):
        sys.exit(
            f"ERROR: {DATA_PATH} not found.\n"
            "Run Phase 2 (python -m src.collector) to collect training data first."
        )

    labels, rows = [], []
    with open(DATA_PATH, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            labels.append(row["label"])
            rows.append([float(row[f"f{i}"]) for i in range(42)])

    if len(rows) == 0:
        sys.exit(f"ERROR: {DATA_PATH} is empty. Collect some samples first.")

    X = np.array(rows, dtype=np.float32)
    y = np.array(labels)
    return X, y


def _check_class_counts(y):
    """Warn and exit if any class has too few samples to train reliably."""
    counts = {label: int((y == label).sum()) for label in GESTURE_LABELS}
    print("Samples per gesture:")
    for label in GESTURE_LABELS:
        n = counts.get(label, 0)
        bar = "█" * n
        print(f"  {label:12s}  {n:4d}  {bar}")
    print()

    missing = [l for l, n in counts.items() if n < MIN_SAMPLES_PER_CLASS]
    if missing:
        sys.exit(
            f"ERROR: these gestures have fewer than {MIN_SAMPLES_PER_CLASS} samples: "
            f"{missing}\nCollect more data before training."
        )


def main():
    # ------------------------------------------------------------------ load
    X, y = _load_data()
    print(f"Loaded {len(X)} total samples from {DATA_PATH}\n")
    _check_class_counts(y)

    # --------------------------------------------------------- train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,  # fixed seed → reproducible split for your report
        stratify=y,
    )
    print(f"Split: {len(X_train)} train  |  {len(X_test)} test\n")

    # --------------------------------------------------------------- pipeline
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=K_NEIGHBORS, metric=DISTANCE_METRIC)),
    ])

    pipeline.fit(X_train, y_train)

    # ------------------------------------------------------------- evaluation
    y_pred = pipeline.predict(X_test)
    accuracy = float((y_pred == y_test).mean())

    print(f"Test accuracy: {accuracy:.1%}\n")
    print("Per-class report (precision / recall / F1):")
    print(
        classification_report(
            y_test, y_pred,
            labels=GESTURE_LABELS,
            zero_division=0,
        )
    )

    # -------------------------------------------------------- confusion matrix
    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred,
        display_labels=GESTURE_LABELS,
        ax=ax,
        colorbar=False,
        xticks_rotation=30,
    )
    ax.set_title(
        f"Gesture Classifier — Confusion Matrix\n"
        f"KNN (K={K_NEIGHBORS}), test accuracy {accuracy:.1%}"
    )
    plt.tight_layout()
    plt.savefig(CM_OUT, dpi=150)
    plt.close()
    print(f"Confusion matrix → {CM_OUT}")

    # -------------------------------------------------------------- save model
    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"Model saved  → {MODEL_OUT}")


if __name__ == "__main__":
    main()
