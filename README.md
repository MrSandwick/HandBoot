# HandBoot — Hand Gesture Windows Controller

Real-time hand gesture recognition via webcam, mapped to Windows system
actions (media, volume, cursor, click, app switching).

Built as a university AI project. Compares a classical **KNN** baseline
against a **PyTorch MLP** on 439 samples collected from the same webcam.
Both models are trained and evaluated on an identical held-out test set.

| Model | Test accuracy |
|-------|--------------|
| KNN (K=5) | 94.3% |
| MLP (42→64→32→7) | 95.5% |

---

## How it works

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
    │  Output: 42-float normalised feature vector
    ▼
┌─────────────────────────────────────────────────────┐
│  Layer 2 — Gesture Classifier  (trained by us)      │
│  KNN  : K=5, StandardScaler, scikit-learn Pipeline  │
│  MLP  : 42→64→32→7, ReLU, Dropout(0.3), PyTorch    │
│  Switch: CLASSIFIER in config.py                    │
│  Input: 42 floats   Output: gesture label string    │
└─────────────────────────────────────────────────────┘
    │
    ▼  hold-to-confirm: 15 consecutive frames must agree (~0.5 s)
    │
    ▼
Windows action  (pyautogui / pycaw)
```

---

## Gesture reference

| Gesture | Action |
|---------|--------|
| Fist | Neutral — does nothing, resets hold window |
| Open palm | Play / pause media |
| Index finger up | Move cursor (tracks fingertip continuously) |
| Pinch (thumb + index) | Mouse click |
| Thumb up | Volume +5% |
| Thumb down | Volume −5% |
| Peace (two fingers) | Alt+Tab |

---

## Setup

Requires **Python 3.13** and a working webcam.

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

> If `Activate.ps1` is blocked:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`

PyTorch is not on the default PyPI index — install the CPU wheel separately:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

---

## Quick start

After setup and training (see [DOCS.md](DOCS.md)):

```powershell
python -m src.recognizer      # live recognition
python -m src.compare         # KNN vs MLP comparison table
```

Switch between classifiers by editing `CLASSIFIER` in `src/config.py`:

```python
CLASSIFIER = "knn"   # or "mlp"
```

---

## Docs

| File | Contents |
|------|----------|
| [DOCS.md](DOCS.md) | Phase-by-phase run guide, project structure, tuning, troubleshooting, dependencies |
| [NOTES.md](NOTES.md) | Design decisions, architecture rationale, training dynamics, KNN vs MLP analysis |
