# Phase 3 — Train the KNN gesture classifier.
# Loads data via data.py, fits a StandardScaler+KNN pipeline, evaluates it,
# and saves models/classifier.pkl and outputs/confusion_matrix.png.

import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import GESTURE_LABELS
from src.data import load_dataset, make_split

DATA_PATH = os.path.join("data", "gestures.csv")
MODEL_OUT = os.path.join("models", "classifier.pkl")
CM_OUT = os.path.join("outputs", "confusion_matrix.png")

# KNN hyper-parameters — easy to tune here without touching any other file
K_NEIGHBORS = 5
DISTANCE_METRIC = "euclidean"

# Minimum samples per gesture before we'll attempt training.
# KNN with K=5 needs at least K+1 samples in the training split per class.
MIN_SAMPLES_PER_CLASS = 10


# Warn and exit if any class has too few samples to train reliably.
def _check_class_counts(y):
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
    X, y = load_dataset(DATA_PATH)
    print(f"Loaded {len(X)} total samples from {DATA_PATH}\n")
    _check_class_counts(y)

    X_train, X_test, y_train, y_test = make_split(X, y)
    print(f"Split: {len(X_train)} train  |  {len(X_test)} test\n")

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=K_NEIGHBORS, metric=DISTANCE_METRIC)),
    ])

    pipeline.fit(X_train, y_train)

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

    os.makedirs("models", exist_ok=True)
    joblib.dump(pipeline, MODEL_OUT)
    print(f"Model saved  → {MODEL_OUT}")


if __name__ == "__main__":
    main()
