"""
Train the LSTM dynamic-gesture classifier.

Run: python -m src.train_lstm

What it does:
  1. Loads dynamic sequences via src.dynamic_data (identical split logic to MLP).
  2. Carves a 15% validation slice from the training set for early stopping.
  3. Trains: (batch, SEQUENCE_LENGTH, 42) → LSTM(hidden=64) → Dropout(0.3)
             → Linear(64, n_classes), CrossEntropyLoss, Adam.
  4. Checkpoints the best-validation-loss state; stops when val loss stalls.
  5. Evaluates the best checkpoint on the held-out test set.
  6. Saves models/lstm.pt and models/lstm_labels.pkl.
  7. Saves outputs/lstm_training_curves.png and outputs/lstm_confusion_matrix.png.

No StandardScaler is applied: features.py already normalises landmark vectors
to a consistent scale (wrist at origin, hand-size divided out), so the raw
feature values are already comparable across sessions and gestures.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
from sklearn.model_selection import train_test_split

from src.config import DYNAMIC_GESTURE_LABELS, SEQUENCE_LENGTH
from src.data import make_split
from src.dynamic_data import DYNAMIC_DATA_DIR, check_class_counts, load_dynamic_dataset

# ── Output paths ──────────────────────────────────────────────────────────────
LSTM_OUT   = os.path.join("models", "lstm.pt")
LABELS_OUT = os.path.join("models", "lstm_labels.pkl")
CURVES_OUT = os.path.join("outputs", "lstm_training_curves.png")
CM_OUT     = os.path.join("outputs", "lstm_confusion_matrix.png")

# ── Hyper-parameters ──────────────────────────────────────────────────────────
INPUT_SIZE   = 42
HIDDEN_SIZE  = 64
NUM_LAYERS   = 1
DROPOUT      = 0.3
LR           = 1e-3
WEIGHT_DECAY = 1e-4
MAX_EPOCHS   = 300
PATIENCE     = 20
VAL_FRAC     = 0.15
BATCH_SIZE   = 16
RANDOM_STATE = 42

torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ── Model ─────────────────────────────────────────────────────────────────────
class GestureLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, n_classes: int,
                 num_layers: int = 1) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        self.drop = nn.Dropout(DROPOUT)
        self.fc   = nn.Linear(hidden_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, input_size)
        _, (h_n, _) = self.lstm(x)   # h_n: (num_layers, batch, hidden_size)
        return self.fc(self.drop(h_n[-1]))   # (batch, n_classes)


def _make_loader(X: np.ndarray, y: np.ndarray,
                 shuffle: bool) -> torch.utils.data.DataLoader:
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Load data ─────────────────────────────────────────────────────────────
    X, y_str = load_dynamic_dataset(DYNAMIC_DATA_DIR)
    print(f"Loaded {len(X)} sequences  shape {X.shape}\n")
    check_class_counts(y_str)

    # ── Split (string labels first, encode after — same pattern as train_mlp) ─
    label_to_idx = {lbl: i for i, lbl in enumerate(DYNAMIC_GESTURE_LABELS)}

    X_trainval, X_test, y_tv_str, y_test_str = make_split(X, y_str)
    y_trainval = np.array([label_to_idx[l] for l in y_tv_str],  dtype=np.int64)
    y_test     = np.array([label_to_idx[l] for l in y_test_str], dtype=np.int64)

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=VAL_FRAC,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )
    print(f"Split: {len(X_train)} train  |  {len(X_val)} val  |  {len(X_test)} test\n")

    # ── Build model ───────────────────────────────────────────────────────────
    n_classes = len(DYNAMIC_GESTURE_LABELS)
    model = GestureLSTM(INPUT_SIZE, HIDDEN_SIZE, n_classes, NUM_LAYERS).to(device)
    print(f"Architecture:\n{model}\n")

    optimiser = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    train_loader = _make_loader(X_train, y_train, shuffle=True)
    val_loader   = _make_loader(X_val,   y_val,   shuffle=False)

    # ── Training loop ─────────────────────────────────────────────────────────
    history: dict[str, list[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
    }
    best_val_loss  = float("inf")
    best_state     = None
    patience_count = 0
    best_epoch     = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        t_loss = t_correct = t_total = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimiser.zero_grad()
            logits = model(Xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimiser.step()
            t_loss    += loss.item() * len(yb)
            t_correct += (logits.argmax(1) == yb).sum().item()
            t_total   += len(yb)

        model.eval()
        v_loss = v_correct = v_total = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                logits = model(Xb)
                loss = criterion(logits, yb)
                v_loss    += loss.item() * len(yb)
                v_correct += (logits.argmax(1) == yb).sum().item()
                v_total   += len(yb)

        tl = t_loss / t_total;  ta = t_correct / t_total
        vl = v_loss / v_total;  va = v_correct / v_total
        history["train_loss"].append(tl);  history["val_loss"].append(vl)
        history["train_acc"].append(ta);   history["val_acc"].append(va)

        if epoch % 20 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}  "
                  f"train loss {tl:.4f}  acc {ta:.1%}  |  "
                  f"val loss {vl:.4f}  acc {va:.1%}")

        if vl < best_val_loss:
            best_val_loss  = vl
            best_epoch     = epoch
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(f"\nEarly stopping at epoch {epoch} "
                      f"(best val loss at epoch {best_epoch}).")
                break

    # ── Test evaluation ───────────────────────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32).to(device))
    y_pred     = logits.argmax(1).cpu().numpy()
    y_pred_str = [DYNAMIC_GESTURE_LABELS[i] for i in y_pred]
    y_test_str_eval = [DYNAMIC_GESTURE_LABELS[i] for i in y_test]

    accuracy = float((y_pred == y_test).mean())
    print(f"\nTest accuracy: {accuracy:.1%}\n")
    print("Per-class report:")
    print(classification_report(
        y_test_str_eval, y_pred_str,
        labels=DYNAMIC_GESTURE_LABELS,
        zero_division=0,
    ))

    # ── Save artifacts ────────────────────────────────────────────────────────
    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    torch.save(best_state, LSTM_OUT)
    joblib.dump(DYNAMIC_GESTURE_LABELS, LABELS_OUT)
    print(f"Model   → {LSTM_OUT}")
    print(f"Labels  → {LABELS_OUT}")

    # ── Training curves ───────────────────────────────────────────────────────
    epochs_range = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs_range, history["train_loss"], label="train")
    ax1.plot(epochs_range, history["val_loss"],   label="val")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Loss"); ax1.legend()

    ax2.plot(epochs_range, history["train_acc"], label="train")
    ax2.plot(epochs_range, history["val_acc"],   label="val")
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy"); ax2.legend()

    fig.suptitle(
        f"LSTM Training Curves — test accuracy {accuracy:.1%}  "
        f"(42→LSTM({HIDDEN_SIZE})→{n_classes}, seq={SEQUENCE_LENGTH})"
    )
    plt.tight_layout()
    plt.savefig(CURVES_OUT, dpi=150)
    plt.close()
    print(f"Curves  → {CURVES_OUT}")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(7, 6))
    ConfusionMatrixDisplay.from_predictions(
        y_test_str_eval, y_pred_str,
        display_labels=DYNAMIC_GESTURE_LABELS,
        ax=ax, colorbar=False, xticks_rotation=30,
    )
    ax.set_title(
        f"Dynamic Gesture LSTM — Confusion Matrix\n"
        f"test accuracy {accuracy:.1%},  seq_len={SEQUENCE_LENGTH}"
    )
    plt.tight_layout()
    plt.savefig(CM_OUT, dpi=150)
    plt.close()
    print(f"Confusion matrix → {CM_OUT}")


if __name__ == "__main__":
    main()
