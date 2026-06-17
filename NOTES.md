# Design Decisions & Tradeoffs

Use this file for your writeup. Updated as each phase is built.

---

## Phase 1 — Hand landmark detection

### Why MediaPipe Hands?
MediaPipe Hands is a two-stage pipeline from Google:
1. **BlazePalm** — a lightweight palm detector that outputs a bounding box.
2. **BlazeLandmark** — a regression model that fits 21 3D keypoints inside that box.

We chose it because: (a) it runs on CPU in real time on a laptop, (b) it's
free and open-source, (c) 21 landmarks is a rich enough representation to
distinguish the gestures we care about, and (d) it handles hand occlusion
better than older approaches.

**Tradeoff:** MediaPipe is a black box. We can't inspect its internals or
retrain it, which is fine here because we're using it as a *feature extractor*,
not as the AI deliverable.

### Why drop the z coordinate?
MediaPipe estimates depth (z) from a single RGB image using monocular depth
cues. It's a relative estimate, not a true measurement, and it's noticeably
noisier than x and y. For *static* gesture classification, the shape of the
gesture in 2D is sufficient. Dropping z keeps the feature vector at 42 floats
(21 joints × 2) instead of 63 and avoids injecting noise.

### Feature normalization design
Two operations, applied in this order:

1. **Translation:** subtract landmark 0 (wrist) from all 21 points.  
   *Why:* makes the feature vector position-invariant. The same gesture
   anywhere on screen produces the same vector.

2. **Scale:** divide all coordinates by ‖landmark 9 − landmark 0‖ (the
   wrist-to-middle-MCP distance).  
   *Why:* this distance scales linearly with how close the hand is to the
   camera. Dividing by it makes the vector distance-invariant, so "thumbs up"
   at arm's length and "thumbs up" close to the camera produce the same vector.

   Choice of landmark 9 (middle MCP): it's the most stable reference point —
   always visible, never occluded by the other fingers for the gestures we use,
   and roughly centrally located in the hand.

### video mode vs. static image mode
We set `static_image_mode=False`. In video mode, MediaPipe tracks the hand
across frames using a Kalman-like filter instead of running the full detector
every frame. This is ~3× faster and produces smoother trajectories, at the
cost of occasionally "sticking" to a stale detection. For live webcam use,
video mode is the right choice.

### MediaPipe API version note
MediaPipe 0.10.x removed the old `mp.solutions.hands` interface (the one most
tutorials show). All versions currently on PyPI (0.10.30+) use the **Tasks API**
(`mediapipe.tasks.python.vision.HandLandmarker`). Key differences worth knowing:

- A model file (`hand_landmarker.task`) must be downloaded separately and passed
  as a path. We auto-download it on first run to `models/`.
- The running mode is set to `VIDEO` (vs `LIVE_STREAM`). In VIDEO mode you call
  `detect_for_video(image, timestamp_ms)` synchronously per frame. LIVE_STREAM
  mode uses a callback and is better for multi-threaded pipelines — VIDEO is
  simpler and sufficient for a single-threaded webcam loop.
- `result.hand_landmarks` is now a plain `list[list[NormalizedLandmark]]`; no
  `.landmark` wrapper. The landmark objects still have `.x`, `.y`, `.z`.
- Drawing utilities (`mp.solutions.drawing_utils`) are also gone; we draw the
  skeleton manually with OpenCV `line`/`circle` calls using the fixed
  `HAND_CONNECTIONS` index list.

### Windows-specific notes
- `pycaw` uses the Windows COM API (Windows Audio Session API / WASAPI).
  It will not work on Linux or macOS. This is acceptable since the project
  targets Windows.
- `pyautogui` has a "failsafe" feature: moving the mouse to the top-left
  corner (0, 0) raises a `FailSafeException`. This is a safety net — do not
  disable it. If the cursor control gesture misbehaves, move to the corner
  to interrupt it.
- OpenCV's `imshow` window must be focused for `waitKey` to capture the Q
  keypress. If Q doesn't quit, click the video window first.

---

## Phase 3 — Gesture classifier

### Why KNN as the first classifier?
K-Nearest Neighbors makes predictions by finding the K training samples with
the smallest Euclidean distance to the query vector and taking a majority vote.
It has no training phase — the model IS the training set. This makes it:
- **Interpretable**: you can always trace a prediction back to specific stored
  examples and ask "do these actually look like that gesture?"
- **Fast to iterate**: adding or removing samples and rerunning train.py is
  sufficient; no gradient descent or convergence to wait for.
- **Good baseline**: with a well-normalized feature space and ~50–100 samples
  per class, KNN routinely achieves high accuracy on pose classification tasks.

Upgrade path if accuracy is poor: swap `KNeighborsClassifier` for
`SVC(kernel='rbf')` (SVM). SVMs generally outperform KNN when class boundaries
are non-linear, but they're harder to interpret. The Pipeline structure in
`train.py` makes this a one-line change.

### Why StandardScaler inside the Pipeline?
Our feature vector is already invariant to position and hand size (from
`features.py`), but the 42 individual coordinate values still have different
ranges depending on the gesture. StandardScaler normalises each feature to
zero mean and unit variance so all dimensions contribute equally to KNN's
Euclidean distance. Without it, features with larger absolute values would
dominate the distance calculation.

Putting the scaler inside a `Pipeline` is important: `pipeline.fit(X_train)`
fits the scaler only on the training set. At test time, `pipeline.predict(X_test)`
applies the *training-set* statistics to the test set. Fitting on the full
dataset before splitting would be **data leakage** — the model would have
seen test-set statistics during training, inflating the reported accuracy.

### Evaluation artifacts
- **Accuracy**: fraction of test samples correctly classified. Single number,
  easy to report, but hides per-class variation.
- **Classification report**: per-class precision (how often the prediction was
  right), recall (how often the true gesture was caught), and F1 (harmonic mean).
  Useful for spotting which gestures the model confuses.
- **Confusion matrix** (`outputs/confusion_matrix.png`): rows = true label,
  columns = predicted label. Off-diagonal cells are misclassifications. Ideal
  matrix is diagonal.
- **Random seed** `random_state=42` in the split ensures the train/test
  partition is identical every time you run the script, making the reported
  accuracy reproducible.

---

## Phase 3b — MLP classifier

### Why add an MLP?

KNN is an excellent, interpretable baseline, but it is not a learned model
in the neural-network sense: it has no parameters and no generalisation beyond
memorising the training set. Adding a small MLP gives a direct, apples-to-apples
comparison on the same data, split, and feature space — the core deliverable
for the deep-learning portion of the assignment.

### Architecture rationale: 42 → 64 → 32 → 7

The input is a 42-float vector (already normalised by `features.py`), and there
are 7 output classes. The hidden layers are deliberately small:

- **Two hidden layers** are sufficient for the task. The gesture boundaries in
  42-dimensional space are relatively simple; a deeper network would overfit at
  this data size (~400 samples).
- **64 and 32 units** follow a funnel pattern: the first layer can form a richer
  intermediate representation; the second compresses it before the linear
  classifier head.
- **ReLU** activations are the standard choice — computationally cheap, no
  vanishing-gradient issue for two-layer networks.
- **Dropout(0.3)** after each hidden layer is the primary regulariser. At each
  training step, 30% of hidden activations are zeroed at random, forcing the
  network to learn redundant representations rather than memorising individual
  paths. At inference time, dropout is disabled (PyTorch handles this via
  `model.eval()`).

### Overfitting risk and mitigations

With ~298 training samples and 7 classes, overfitting is the main risk.
Three mitigations are layered:

1. **Dropout(0.3)** — primary regulariser (see above).
2. **L2 weight decay (1e-4)** in Adam — penalises large weights, shrinks the
   effective model capacity without reducing architecture size.
3. **Early stopping (patience=20)** — a 15% validation slice (~45 samples) is
   held out from the training set. Training halts when validation loss fails to
   improve for 20 consecutive epochs; the best-validation checkpoint is saved.
   This prevents over-training to noise in the small dataset.

The val slice is carved *from the training set only*, not from the 20% test set,
so the test set remains fully held out and the reported test accuracy is unbiased.

### Training dynamics (observed)

| Epoch | Train loss | Train acc | Val loss | Val acc |
|-------|-----------|-----------|----------|---------|
| 1     | 1.93      | 21.8%     | 1.87     | 32.1%   |
| 20    | 0.55      | 81.2%     | 0.44     | 83.0%   |
| 40    | 0.28      | 91.9%     | 0.26     | 94.3%   |
| 46    | —         | —         | —        | — *(best checkpoint)* |
| 66    | —         | —         | —        | — *(early stop, patience=20)* |

Val accuracy converged around epoch 40 (~94% on the val slice). The train loss
continued decreasing slightly while val loss stalled — the mild overfitting signal
that early stopping is designed to catch. The model trained in 66 epochs total,
well within the 300-epoch budget.

### Results: KNN vs MLP (88-sample test set, same 80/20 stratified split)

| Model | Overall accuracy |
|-------|-----------------|
| KNN (K=5) | **94.3%** |
| MLP (42→64→32→7) | **95.5%** |

Full per-class breakdown (test set, n=88):

| Gesture      | KNN prec | KNN rec | KNN F1 | MLP prec | MLP rec | MLP F1 | n  |
|-------------|----------|---------|--------|----------|---------|--------|----|
| fist        | 0.85     | 0.79    | 0.81   | 0.86     | 0.86    | 0.86   | 14 |
| open_palm   | 1.00     | 1.00    | 1.00   | 0.94     | 1.00    | 0.97   | 17 |
| index_up    | 0.92     | 1.00    | 0.96   | 1.00     | 1.00    | 1.00   | 11 |
| pinch       | 0.82     | 0.82    | 0.82   | 0.90     | 0.82    | 0.86   | 11 |
| thumb_up    | 1.00     | 1.00    | 1.00   | 1.00     | 1.00    | 1.00   | 10 |
| thumb_down  | 1.00     | 1.00    | 1.00   | 1.00     | 1.00    | 1.00   | 12 |
| peace       | 1.00     | 1.00    | 1.00   | 1.00     | 1.00    | 1.00   | 13 |
| **macro avg** | **0.94** | **0.94** | **0.94** | **0.96** | **0.95** | **0.96** | 88 |

**Strongest classes for both models:** `thumb_up`, `thumb_down`, `peace` —
perfect F1 across the board. These gestures have highly distinctive landmark
configurations with no inter-class ambiguity.

**Weakest class: `fist`** — the only class where both models struggle noticeably
(KNN F1=0.81, MLP F1=0.86). Fist is the neutral resting state and occupies a
region of pose space adjacent to several other gestures (pinch, slightly closed
hand). Samples are also likely more variable since users return to fist as a
transition pose, not as a deliberate held gesture.

**`pinch`** is the second-weakest class (KNN F1=0.82, MLP F1=0.86). Pinch is
visually similar to fist at partial closure, and the 42-float vector encodes
only relative joint positions — it cannot measure fingertip proximity directly.
Both models handle it comparably; more diverse training samples would help both.

### Honest comparison note

The MLP marginally outperforms KNN on this test set (95.5% vs 94.3%), but the
1.2-percentage-point gap is within the noise of an 88-sample test set and should
not be over-interpreted. Both models handle 5 of the 7 classes perfectly; the
difference is concentrated in `fist` where the MLP gains 5 F1 points.

The result is still scientifically interesting: with only ~300 training samples,
heavy regularisation (dropout + weight decay + early stopping), and a small
architecture, the MLP matches and slightly exceeds a well-tuned KNN. This is
consistent with the literature — MLPs can generalise better than KNN when the
decision boundary is non-linear, even at small data sizes, provided overfitting
is controlled. It is equally valid if the result reverses on a different random
seed or data collection session; the methodology (identical split, honest
evaluation) is the contribution, not the margin.

---

## Phase 4 & 5 — Recognition and Windows control

### Hold-to-confirm design
A single-frame prediction is noisy — your hand passes through intermediate
poses during transitions. Firing an action on every frame would also repeat
hundreds of times per second. The fix is a rolling window (`collections.deque`
of length `HOLD_FRAMES`): an action fires only when every slot in the window
agrees on the same non-neutral gesture. Returning to the neutral gesture (fist)
clears the window, preventing the same gesture from re-firing until the user
consciously resets. `HOLD_FRAMES` lives in `config.py` and can be tuned without
touching any other file.

### Discrete vs. continuous actions
Most actions are one-shot (play/pause, click, volume, Alt+Tab): they fire once
on confirmation. Cursor movement (`index_up`) is different — it must track the
fingertip in real time, not just fire once. The recognizer calls
`controller.update_continuous()` every frame for this, separate from the
confirmation logic.

### Cursor mapping
Index fingertip (MediaPipe landmark 8) has coordinates in [0, 1] relative to
the frame. We multiply by screen resolution to get pixel coordinates. The x
axis is flipped (`MIRROR_CURSOR = True`) because webcam feeds are typically
mirrored — this makes rightward hand movement move the cursor right, which
feels natural. `MIRROR_CURSOR` is a constant in `controller.py`.

### Volume control via pycaw
`pycaw` wraps the Windows Audio Session API (WASAPI) via COM. We get a pointer
to `IAudioEndpointVolume`, then call `GetMasterVolumeLevelScalar()` /
`SetMasterVolumeLevelScalar()` to read and write the system master volume as a
float in [0, 1]. The step size (`VOLUME_STEP = 0.05`) gives ±5% per confirmed
gesture. This API is Windows-only and will not work on Linux or macOS.

### Media play/pause
`pyautogui.press('playpause')` sends the virtual Play/Pause media key. This
works with any application that registers the global media key handler
(Spotify, browsers, VLC, Windows Media Player). It does not target a specific
app — it uses the OS-level media key routing.
