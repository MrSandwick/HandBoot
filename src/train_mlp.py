"""
Phase 3b — Train the MLP gesture classifier.

Run: python -m src.train_mlp

What it does:
  1. Loads and splits data via src.data — identical partition to the KNN.
  2. Carves a 15% validation slice from the training set for early stopping.
  3. Fits a StandardScaler on the training set only; applies it to val and test.
  4. Trains: 42 → 64 → 32 → n_classes, ReLU, Dropout(0.3), CrossEntropyLoss, Adam.
  5. Checkpoints the best-validation-loss state; stops when val loss stalls.
  6. Evaluates the best checkpoint on the held-out test set.
  7. Saves models/mlp.pt, models/scaler.pkl, models/mlp_labels.pkl.
  8. Saves outputs/mlp_training_curves.png.
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import GESTURE_LABELS
from src.data import DATA_PATH, load_dataset, make_split

# ── Output paths ──────────────────────────────────────────────────────────────
MLP_OUT    = os.path.join("models", "mlp.pt")
SCALER_OUT = os.path.join("models", "scaler.pkl")
LABELS_OUT = os.path.join("models", "mlp_labels.pkl")
CURVES_OUT = os.path.join("outputs", "mlp_training_curves.png")

# ── Hyper-parameters ──────────────────────────────────────────────────────────
HIDDEN_1      = 64
HIDDEN_2      = 32
DROPOUT       = 0.3
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
MAX_EPOCHS    = 300
PATIENCE      = 20    # early-stop if val loss doesn't improve for this many epochs
VAL_FRAC      = 0.15  # held out from the training set (not from the 20% test set)
BATCH_SIZE    = 32
RANDOM_STATE  = 42

# ── Reproducibility ───────────────────────────────────────────────────────────
torch.manual_seed(RANDOM_STATE)
np.random.seed(RANDOM_STATE)


# ── Model ─────────────────────────────────────────────────────────────────────
class GestureNet(nn.Module):
    def __init__(self, n_features: int, n_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_features, HIDDEN_1),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_1, HIDDEN_2),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _make_loader(X: np.ndarray, y: np.ndarray, shuffle: bool) -> torch.utils.data.DataLoader:
    ds = torch.utils.data.TensorDataset(
        torch.tensor(X, dtype=torch.float32),
        torch.tensor(y, dtype=torch.long),
    )
    return torch.utils.data.DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    # ── Data ──────────────────────────────────────────────────────────────────
    X, y_str = load_dataset(DATA_PATH)
    print(f"Loaded {len(X)} samples\n")

    label_to_idx = {lbl: i for i, lbl in enumerate(GESTURE_LABELS)}

    # Outer 80/20 split on string labels — identical to KNN's split so both
    # models see exactly the same test samples. Encode to integers afterwards.
    X_trainval, X_test, y_tv_str, y_test_str_raw = make_split(X, y_str)
    y_trainval = np.array([label_to_idx[lbl] for lbl in y_tv_str],       dtype=np.int64)
    y_test     = np.array([label_to_idx[lbl] for lbl in y_test_str_raw], dtype=np.int64)

    # Inner val slice carved from the training portion only.
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=VAL_FRAC,
        random_state=RANDOM_STATE,
        stratify=y_trainval,
    )
    print(f"Split: {len(X_train)} train  |  {len(X_val)} val  |  {len(X_test)} test\n")

    # ── Scaling (fit on train only) ────────────────────────────────────────────
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val   = scaler.transform(X_val)
    X_test  = scaler.transform(X_test)

    # ── Model, optimiser, loss ────────────────────────────────────────────────
    n_classes = len(GESTURE_LABELS)
    model = GestureNet(n_features=42, n_classes=n_classes).to(device)
    print(f"Architecture:\n{model}\n")

    optimiser = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    criterion = nn.CrossEntropyLoss()

    train_loader = _make_loader(X_train, y_train, shuffle=True)
    val_loader   = _make_loader(X_val,   y_val,   shuffle=False)

    # ── Training loop ─────────────────────────────────────────────────────────
    history: dict[str, list[float]] = {
        "train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []
    }
    best_val_loss   = float("inf")
    best_state      = None
    patience_count  = 0
    best_epoch      = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # -- train --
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

        # -- validate --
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

        tl, ta = t_loss / t_total, t_correct / t_total
        vl, va = v_loss / v_total, v_correct / v_total

        history["train_loss"].append(tl)
        history["val_loss"].append(vl)
        history["train_acc"].append(ta)
        history["val_acc"].append(va)

        if epoch % 20 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:3d}  "
                f"train loss {tl:.4f}  acc {ta:.1%}  |  "
                f"val loss {vl:.4f}  acc {va:.1%}"
            )

        # -- early stopping --
        if vl < best_val_loss:
            best_val_loss  = vl
            best_epoch     = epoch
            best_state     = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_count = 0
        else:
            patience_count += 1
            if patience_count >= PATIENCE:
                print(
                    f"\nEarly stopping at epoch {epoch} "
                    f"(best val loss at epoch {best_epoch})."
                )
                break

    # ── Test evaluation (best checkpoint) ─────────────────────────────────────
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        logits = model(torch.tensor(X_test, dtype=torch.float32).to(device))
    y_pred = logits.argmax(1).cpu().numpy()

    y_pred_str = [GESTURE_LABELS[i] for i in y_pred]
    y_test_str = [GESTURE_LABELS[i] for i in y_test]

    accuracy = float((y_pred == y_test).mean())
    print(f"\nTest accuracy: {accuracy:.1%}\n")
    print("Per-class report (precision / recall / F1):")
    print(classification_report(y_test_str, y_pred_str, labels=GESTURE_LABELS, zero_division=0))

    # ── Save artifacts ────────────────────────────────────────────────────────
    os.makedirs("models",  exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    torch.save(best_state, MLP_OUT)
    joblib.dump(scaler,        SCALER_OUT)
    joblib.dump(GESTURE_LABELS, LABELS_OUT)
    print(f"Model     → {MLP_OUT}")
    print(f"Scaler    → {SCALER_OUT}")
    print(f"Labels    → {LABELS_OUT}")

    # ── Training curves ───────────────────────────────────────────────────────
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(epochs, history["train_loss"], label="train")
    ax1.plot(epochs, history["val_loss"],   label="val")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Cross-entropy loss")
    ax1.set_title("Loss")
    ax1.legend()

    ax2.plot(epochs, history["train_acc"], label="train")
    ax2.plot(epochs, history["val_acc"],   label="val")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Accuracy")
    ax2.legend()

    fig.suptitle(
        f"MLP Training Curves  —  test accuracy {accuracy:.1%}  "
        f"(42→{HIDDEN_1}→{HIDDEN_2}→{n_classes}, dropout={DROPOUT})"
    )
    plt.tight_layout()
    plt.savefig(CURVES_OUT, dpi=150)
    plt.close()
    print(f"Curves    → {CURVES_OUT}")


if __name__ == "__main__":
    main()
