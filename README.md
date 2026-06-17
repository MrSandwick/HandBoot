# HandBoot — Hand Gesture Windows Controller

A real-time computer-vision application that tracks hand poses through a webcam
and maps them to Windows system actions (media control, cursor movement, volume,
app switching). Built as a university AI class project.

---

## How it works — two-layer AI design

The system deliberately separates two concerns:

```
Webcam frame
    │
    ▼
┌─────────────────────────────────────────────────────┐
│  Layer 1 — Feature Extractor  (NOT trained by us)   │
│  MediaPipe HandLandmarker (BlazePalm + BlazeLandmark)│
│  Output: 21 (x, y, z) landmarks per frame           │
└─────────────────────────────────────────────────────┘
    │
    ▼  features.py: translate to wrist origin, scale by hand size, drop z
    │  Output: 42-float normalized feature vector
    ▼
┌─────────────────────────────────────────────────────┐
│  Layer 2 — Gesture Classifier  (trained by us)      │
│  KNN  : K=5, StandardScaler, scikit-learn Pipeline  │
│  MLP  : 42→64→32→7, ReLU, Dropout(0.3), PyTorch    │
│  Switch: CLASSIFIER in config.py                    │
│  Input: 42 floats   Output: gesture label string    │
└─────────────────────────────────────────────────────┘
    │
    ▼  hold-to-confirm: N consecutive frames must agree
    │
    ▼
Windows action  (pyautogui / pycaw)
```

**Layer 1** is a pre-trained black-box model; we use it as a feature extractor
only. **Layer 2** is the ML deliverable: we collect our own data, train it, and
evaluate it.

---

## Project structure

```
HandBoot/
├── src/
│   ├── config.py        Central config: gesture labels, hold threshold,
│   │                    gesture→action map, CLASSIFIER switch.
│   ├── data.py          Shared CSV loader + stratified split (used by both
│   │                    train.py and train_mlp.py for identical partitions).
│   ├── features.py      Landmark normalization: translate + scale → 42-float vector.
│   ├── landmarks.py     Phase 1: live webcam feed with skeleton overlay.
│   ├── collector.py     Phase 2: interactive data collection → data/gestures.csv.
│   ├── train.py         Phase 3a: train KNN classifier, evaluate, save model.
│   ├── train_mlp.py     Phase 3b: train MLP classifier, save model + scaler + labels.
│   ├── compare.py       Phase 3c: KNN vs MLP side-by-side evaluation table.
│   ├── recognizer.py    Phase 4/5: real-time recognition + Windows actions.
│   └── controller.py    Phase 5: Windows action dispatcher (pyautogui + pycaw).
├── data/
│   └── gestures.csv     Collected training samples (label + 42 floats per row).
├── models/
│   ├── hand_landmarker.task   MediaPipe model file (auto-downloaded on first run).
│   ├── classifier.pkl         Trained KNN pipeline (written by train.py).
│   ├── mlp.pt                 MLP state_dict checkpoint (written by train_mlp.py).
│   ├── scaler.pkl             StandardScaler fit on MLP training split.
│   └── mlp_labels.pkl         Gesture label list (index → string) for MLP output.
├── outputs/
│   ├── confusion_matrix.png       KNN evaluation figure.
│   ├── mlp_confusion_matrix.png   MLP evaluation figure.
│   └── mlp_training_curves.png    Train/val loss and accuracy vs epoch.
├── requirements.txt
├── README.md            This file.
└── NOTES.md             Design decisions and tradeoffs (use for your writeup).
```

---

## Setup

Requires **Python 3.13** and a working webcam.

```powershell
# 1. Create and activate the virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# 2. Install dependencies (use python -m pip, not bare pip)
python -m pip install -r requirements.txt
```

> **Windows note:** if `Activate.ps1` is blocked, run once:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

---

## Running the project

Each phase is a standalone script. Run them in order the first time.

### Phase 1 — Live webcam + skeleton

```powershell
python -m src.landmarks
```

Opens a webcam window with the 21-point hand skeleton drawn in real time.
Press **Q** to quit. Confirms the MediaPipe pipeline is working.

On first run, downloads `hand_landmarker.task` (~5 MB) to `models/`.

---

### Phase 2 — Data collection

```powershell
python -m src.collector
```

Interactive collection tool. Hold a gesture in front of the webcam, then:

| Key | Action |
|-----|--------|
| `1` | Select **fist** (neutral / resting state) |
| `2` | Select **open\_palm** |
| `3` | Select **index\_up** |
| `4` | Select **pinch** |
| `5` | Select **thumb\_up** |
| `6` | Select **thumb\_down** |
| `7` | Select **peace** |
| `SPACE` | Capture one sample of the selected gesture |
| `Q` | Quit and print totals |

Samples are appended to `data/gestures.csv` (sessions accumulate; nothing is
overwritten). Aim for **50–100 samples per gesture**. Vary your hand position,
distance from the camera, and slight rotations to build a diverse dataset.

---

### Phase 3 — Train and evaluate

```powershell
python -m src.train
```

1. Loads `data/gestures.csv`.
2. Splits 80/20 train/test (stratified by class).
3. Trains a KNN classifier (K=5) with StandardScaler preprocessing.
4. Prints overall accuracy and per-class precision / recall / F1.
5. Saves `outputs/confusion_matrix.png`.
6. Saves the trained pipeline to `models/classifier.pkl`.

Expected output with ~400 samples: **90–96% test accuracy**.

To tune `K` or switch to SVM, edit the constants at the top of `train.py`
and re-run — the Pipeline structure means it's a one-line change.

---

### Phase 3b — Train the MLP classifier

```powershell
python -m src.train_mlp
```

1. Loads `data/gestures.csv` via `src/data.py` — **identical split** to the KNN.
2. Carves a 15% validation slice from the training set for early stopping.
3. Fits a `StandardScaler` on the training set only; applies it to val and test.
4. Trains a small MLP: **42 → 64 → 32 → 7**, ReLU activations, Dropout(0.3).
5. Prints per-class accuracy, precision, recall, and F1 for the best checkpoint.
6. Saves `outputs/mlp_training_curves.png` (train/val loss and accuracy vs epoch).
7. Saves the checkpoint, scaler, and label list to `models/`.

Runs on **CPU by default** (CUDA used automatically if available). Training
typically converges in under 100 epochs on ~400 samples.

> **Windows install note:** PyTorch is not on the default PyPI index.
> Install the CPU wheel once with:
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cpu
> ```

---

### Phase 3c — Compare KNN vs MLP

```powershell
python -m src.compare
```

Loads both trained models and evaluates them on the **same test set**.
Prints a side-by-side table of overall accuracy and per-class
precision / recall / F1, then saves `outputs/mlp_confusion_matrix.png`.

---

### Phase 4 / 5 — Real-time recognition + Windows control

```powershell
python -m src.recognizer
```

Loads the trained model and runs live gesture recognition.

**On-screen display:**
- Top bar: current frame's instantaneous prediction
- Blue/green progress bar: fills as you hold a gesture steady
- Large centred label: flashes for ~1 second on confirmation

**Hold-to-confirm:** a gesture must be predicted consistently for
`HOLD_FRAMES` consecutive frames (default: 15 ≈ 0.5 s) before its action
fires. Returning to **fist** resets the window.

---

## Gesture → Action reference

| Gesture | Action |
|---------|--------|
| Fist | **Neutral** — does nothing, resets hold window |
| Open palm | Play / pause media |
| Index finger up | Move cursor (tracks fingertip continuously) |
| Pinch (thumb + index) | Mouse click at current cursor position |
| Thumb up | Volume +5% |
| Thumb down | Volume −5% |
| Peace (two fingers) | Alt+Tab (switch app) |

---

## Tuning

All tuneable constants are in `src/config.py` or at the top of the relevant
script. No other file needs to change.

| Constant | File | Effect |
|----------|------|--------|
| `CLASSIFIER` | `config.py` | `"knn"` or `"mlp"` — selects which trained model the recognizer loads. |
| `HOLD_FRAMES` | `config.py` | Frames required to confirm a gesture. Higher = fewer false triggers, slower response. |
| `GESTURE_ACTIONS` | `config.py` | Gesture → action mapping. Change a value to remap. |
| `GESTURE_LABELS` | `config.py` | Add a name here, collect samples, retrain. |
| `K_NEIGHBORS` | `train.py` | KNN neighbourhood size. |
| `VOLUME_STEP` | `controller.py` | Volume change per confirmed gesture (default 5%). |
| `MIRROR_CURSOR` | `controller.py` | Flip cursor x-axis. Set `False` if movement feels backwards. |

---

## Adding a new gesture

1. Add its name to `GESTURE_LABELS` in `config.py`.
2. Add a `"name": "action"` entry to `GESTURE_ACTIONS` in `config.py`.
3. If the action is new, add an `elif` branch to `_dispatch()` in `controller.py`.
4. Run `src/collector.py` and collect samples under the new label.
5. Re-run `src/train.py` to retrain.

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'cv2'` | Run `python -m pip install -r requirements.txt` (use `python -m pip`, not bare `pip`) |
| `module 'mediapipe' has no attribute 'solutions'` | MediaPipe 0.10.30+ removed the old API. The code uses the Tasks API; make sure you have the latest `src/landmarks.py`. |
| Cursor moves backwards | Set `MIRROR_CURSOR = False` in `controller.py` |
| Gestures fire too easily / too slowly | Adjust `HOLD_FRAMES` in `config.py` |
| Volume control unavailable | `comtypes` may need updating: `python -m pip install --upgrade comtypes` |
| pyautogui failsafe triggered | Move mouse to top-left corner (0, 0) intentionally stops the app — this is the emergency stop |
| Low accuracy on a specific gesture | Collect more diverse samples for that gesture and retrain |

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `mediapipe` | Pre-trained hand landmark detection (Layer 1) |
| `opencv-python` | Webcam capture and frame display |
| `numpy` | Numeric array operations for feature vectors |
| `scikit-learn` | KNN classifier, StandardScaler, Pipeline, evaluation metrics |
| `matplotlib` | Confusion matrix figure |
| `pyautogui` | Keyboard/mouse control (media keys, cursor, click, Alt+Tab) |
| `pycaw` | Windows volume control via WASAPI/COM |
| `comtypes` | COM interop required by pycaw |
| `joblib` | Model serialisation (save/load `.pkl`) |
| `torch` | MLP training and inference (CPU-only wheel recommended on Windows) |
