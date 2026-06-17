"""
KNN vs MLP side-by-side comparison on the same held-out test set.

Run: python -m src.compare

Both models must be trained first:
  python -m src.train      # KNN → models/classifier.pkl
  python -m src.train_mlp  # MLP → models/mlp.pt + scaler + labels

Prints overall accuracy and per-class precision/recall/F1 for both models,
then saves outputs/mlp_confusion_matrix.png.
"""

import os
import sys

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, classification_report

from src.config import GESTURE_LABELS
from src.data import DATA_PATH, load_dataset, make_split
from src.train_mlp import GestureNet

# ── Paths ─────────────────────────────────────────────────────────────────────
KNN_PATH    = os.path.join("models", "classifier.pkl")
MLP_PATH    = os.path.join("models", "mlp.pt")
SCALER_PATH = os.path.join("models", "scaler.pkl")
LABELS_PATH = os.path.join("models", "mlp_labels.pkl")
MLP_CM_OUT  = os.path.join("outputs", "mlp_confusion_matrix.png")


def _require(path: str, hint: str) -> None:
    if not os.path.exists(path):
        sys.exit(f"ERROR: {path} not found.\n{hint}")


def _knn_predict(X_test: np.ndarray) -> np.ndarray:
    _require(KNN_PATH, "Run: python -m src.train")
    pipeline = joblib.load(KNN_PATH)
    return pipeline.predict(X_test)


def _mlp_predict(X_test: np.ndarray) -> np.ndarray:
    for p, hint in [
        (MLP_PATH,    "Run: python -m src.train_mlp"),
        (SCALER_PATH, "Run: python -m src.train_mlp"),
        (LABELS_PATH, "Run: python -m src.train_mlp"),
    ]:
        _require(p, hint)

    scaler = joblib.load(SCALER_PATH)
    labels = joblib.load(LABELS_PATH)

    model = GestureNet(n_features=42, n_classes=len(labels))
    model.load_state_dict(torch.load(MLP_PATH, map_location="cpu", weights_only=True))
    model.eval()

    X_scaled = scaler.transform(X_test).astype(np.float32)
    with torch.no_grad():
        logits = model(torch.from_numpy(X_scaled))
    idx = logits.argmax(1).numpy()
    return np.array([labels[i] for i in idx])


def _print_table(y_test: np.ndarray, y_knn: np.ndarray, y_mlp: np.ndarray) -> None:
    acc_knn = float((y_knn == y_test).mean())
    acc_mlp = float((y_mlp == y_test).mean())

    knn_r = classification_report(
        y_test, y_knn, labels=GESTURE_LABELS, zero_division=0, output_dict=True
    )
    mlp_r = classification_report(
        y_test, y_mlp, labels=GESTURE_LABELS, zero_division=0, output_dict=True
    )

    sep = "=" * 72
    print(f"\n{sep}")
    print(f"  KNN vs MLP — {len(y_test)} test samples, stratified 80/20 split")
    print(sep)
    print(f"\n  Overall accuracy:   KNN {acc_knn:.1%}    MLP {acc_mlp:.1%}\n")

    col = f"  {'Gesture':<14}  {'prec':>6} {'rec':>6} {'F1':>6}    {'prec':>6} {'rec':>6} {'F1':>6}   {'n':>4}"
    head = f"  {'':14}  {'── KNN ──────────────':22}  {'── MLP ──────────────':22}"
    print(head)
    print(col)
    print("  " + "-" * 68)

    for lbl in GESTURE_LABELS:
        k = knn_r[lbl]
        m = mlp_r[lbl]
        print(
            f"  {lbl:<14}  "
            f"{k['precision']:6.2f} {k['recall']:6.2f} {k['f1-score']:6.2f}    "
            f"{m['precision']:6.2f} {m['recall']:6.2f} {m['f1-score']:6.2f}   "
            f"{int(k['support']):>4}"
        )

    print("  " + "-" * 68)
    for avg in ("macro avg", "weighted avg"):
        k = knn_r[avg]
        m = mlp_r[avg]
        lbl_str = avg.replace(" avg", " avg")
        print(
            f"  {lbl_str:<14}  "
            f"{k['precision']:6.2f} {k['recall']:6.2f} {k['f1-score']:6.2f}    "
            f"{m['precision']:6.2f} {m['recall']:6.2f} {m['f1-score']:6.2f}   "
            f"{int(k['support']):>4}"
        )
    print()


def _save_mlp_cm(y_test: np.ndarray, y_mlp: np.ndarray) -> None:
    acc = float((y_mlp == y_test).mean())
    os.makedirs("outputs", exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_mlp,
        display_labels=GESTURE_LABELS,
        ax=ax,
        colorbar=False,
        xticks_rotation=30,
    )
    ax.set_title(
        f"Gesture Classifier — Confusion Matrix\n"
        f"MLP (42→64→32→7), test accuracy {acc:.1%}"
    )
    plt.tight_layout()
    plt.savefig(MLP_CM_OUT, dpi=150)
    plt.close()
    print(f"MLP confusion matrix → {MLP_CM_OUT}")


def main() -> None:
    X, y_str = load_dataset(DATA_PATH)
    _, X_test, _, y_test = make_split(X, y_str)
    print(f"Test set: {len(X_test)} samples\n")

    y_knn = _knn_predict(X_test)
    y_mlp = _mlp_predict(X_test)

    _print_table(y_test, y_knn, y_mlp)
    _save_mlp_cm(y_test, y_mlp)


if __name__ == "__main__":
    main()
