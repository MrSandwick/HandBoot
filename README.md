# HandBoot — Hand Gesture Windows Controller

Real-time hand gesture recognition via webcam, mapped to Windows system
actions (media, volume, cursor, click, app switching).

Built as a university AI project. Compares a classical **KNN** baseline
against a **PyTorch MLP** on 439 samples (static gestures), and adds an
**LSTM** for dynamic gesture recognition from 30-frame sequences.
All models are trained and evaluated on identical held-out test sets.

| Model | Type | Test accuracy |
|-------|------|--------------|
| KNN (K=5) | static | 94.3% |
| MLP (42→64→32→7) | static | 95.5% |
| LSTM (42→LSTM(64)→5) | dynamic | 79.6% |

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
    │  Output: 42-float normalised feature vector per frame
    ▼
┌──────────────────────────────────────┐  ┌──────────────────────────────────────┐
│  Static mode  (MODE="static")        │  │  Dynamic mode  (MODE="dynamic")      │
│  Layer 2 — Gesture Classifier        │  │  Layer 2 — Sequence Classifier       │
│  KNN : K=5, StandardScaler          │  │  LSTM: 42→LSTM(64)→Dropout(0.3)→5   │
│  MLP : 42→64→32→7, ReLU, Dropout   │  │  Sliding deque: 30 frames (~1 s)     │
│  Switch: CLASSIFIER in config.py    │  │  Cooldown: 20 frames after each fire │
│  Output: gesture label string       │  │  Output: gesture label string        │
└──────────────────────────────────────┘  └──────────────────────────────────────┘
    │                                          │
    ▼  hold-to-confirm (15 frames)             ▼  single-shot on full buffer
    │                                          │
    └──────────────────┬───────────────────────┘
                       ▼
            Windows action  (pyautogui / pycaw)
```

---

## Gesture reference

**Static gestures** (`MODE="static"`) — hold steady for ~0.5 s to confirm:

| Gesture | Action |
|---------|--------|
| Fist | Neutral — does nothing, resets hold window |
| Open palm | Play / pause media |
| Index finger up | Move cursor (tracks fingertip continuously) |
| Pinch (thumb + index) | Mouse click |
| Thumb up | Volume +5% |
| Thumb down | Volume −5% |
| Peace (two fingers) | Alt+Tab |

**Dynamic gestures** (`MODE="dynamic"`) — perform motion over ~1 s:

| Gesture | Action |
|---------|--------|
| Neutral (idle hand) | Does nothing |
| Swipe left | Previous track |
| Swipe right | Next track |
| Circle | Open Windows Settings (Win+I) |
| Wave | Show desktop (Win+D) |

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
python -m src.recognizer      # live recognition (static or dynamic, see config.py)
python -m src.compare         # KNN vs MLP comparison table
```

Switch between modes and classifiers in `src/config.py`:

```python
MODE       = "static"   # "static" or "dynamic"
CLASSIFIER = "mlp"      # "knn" or "mlp"  (static mode only)
```

---

## Docs

| File | Contents |
|------|----------|
| [DOCS.md](DOCS.md) | Phase-by-phase run guide, project structure, tuning, troubleshooting, dependencies |
| [NOTES.md](NOTES.md) | Design decisions, architecture rationale, training dynamics, KNN vs MLP analysis |
