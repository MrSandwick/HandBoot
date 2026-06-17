"""
Phase 4 — Real-time gesture recognition with hold-to-confirm logic.

Run: python -m src.recognizer

What it does:
  1. Loads the trained classifier from models/classifier.pkl.
  2. Opens the webcam with the same MediaPipe pipeline as Phase 1.
  3. Each frame: normalize landmarks → predict gesture label.
  4. Applies hold-to-confirm: fills a rolling window (deque) with the last
     HOLD_FRAMES predictions. A gesture is "confirmed" only when every slot
     in the window agrees on the same non-neutral label.
  5. Displays live prediction, a hold progress bar, and the confirmed label.
  6. Calls controller.fire_action(gesture) when a gesture is confirmed,
     then resets the window so the same gesture can't re-fire until you
     return to neutral (fist) first.

Press Q to quit.

HOLD-TO-CONFIRM DESIGN
-----------------------
Problem: a single-frame prediction is noisy. If we fired an action on every
frame the same gesture could trigger hundreds of times per second.

Solution: require HOLD_FRAMES consecutive frames of agreement before firing.
The deque always holds exactly HOLD_FRAMES entries (older ones drop off the
left automatically). If all entries are the same non-neutral gesture, fire.

This also prevents accidental triggers from brief transitional poses — your
hand has to settle into the gesture before anything happens. The threshold is
tunable in config.py without touching this file.

NEUTRAL GESTURE
---------------
"fist" is the resting state. It never triggers an action. Returning to fist
after a confirmed gesture resets the hold window, making the system ready for
the next intentional gesture.
"""

import collections
import os
import sys
import time
import urllib.request

import cv2
import joblib
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.config import (
    CLASSIFIER,
    DYNAMIC_COOLDOWN_FRAMES,
    DYNAMIC_GESTURE_LABELS,
    GESTURE_LABELS,
    HAND_CONNECTIONS,
    HOLD_FRAMES,
    MODE,
    MODEL_PATH,
    MODEL_URL,
    SEQUENCE_LENGTH,
)
from src.features import normalize_landmarks

CLASSIFIER_PATH  = os.path.join("models", "classifier.pkl")
MLP_PATH         = os.path.join("models", "mlp.pt")
MLP_SCALER_PATH  = os.path.join("models", "scaler.pkl")
MLP_LABELS_PATH  = os.path.join("models", "mlp_labels.pkl")
LSTM_PATH        = os.path.join("models", "lstm.pt")
LSTM_LABELS_PATH = os.path.join("models", "lstm_labels.pkl")
NEUTRAL_GESTURE  = "fist"
NEUTRAL_DYNAMIC  = "neutral"


def _load_classifier():
    """Return a predict(vec: np.ndarray) -> str callable for the active CLASSIFIER."""
    if CLASSIFIER == "knn":
        if not os.path.exists(CLASSIFIER_PATH):
            sys.exit(
                f"ERROR: {CLASSIFIER_PATH} not found.\n"
                "Run Phase 3 (python -m src.train) first."
            )
        pipeline = joblib.load(CLASSIFIER_PATH)
        print(f"Loaded KNN from {CLASSIFIER_PATH}")
        return lambda vec: pipeline.predict(vec.reshape(1, -1))[0]

    if CLASSIFIER == "mlp":
        import torch
        from src.train_mlp import GestureNet
        for path in (MLP_PATH, MLP_SCALER_PATH, MLP_LABELS_PATH):
            if not os.path.exists(path):
                sys.exit(
                    f"ERROR: {path} not found.\n"
                    "Run Phase 3b (python -m src.train_mlp) first."
                )
        scaler = joblib.load(MLP_SCALER_PATH)
        labels = joblib.load(MLP_LABELS_PATH)
        model  = GestureNet(n_features=42, n_classes=len(labels))
        model.load_state_dict(torch.load(MLP_PATH, map_location="cpu", weights_only=True))
        model.eval()
        print(f"Loaded MLP from {MLP_PATH}")

        def _predict(vec):
            import numpy as np
            x = scaler.transform(vec.reshape(1, -1)).astype(np.float32)
            with torch.no_grad():
                logits = model(torch.from_numpy(x))
            return labels[logits.argmax(1).item()]

        return _predict

    sys.exit(
        f"ERROR: unknown CLASSIFIER '{CLASSIFIER}' in config.py. "
        "Use 'knn' or 'mlp'."
    )


def _download_model():
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model → {MODEL_PATH}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def _draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (0, 200, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def _draw_hud(frame, instant_label, hold_window, confirmed_label, confirmed_until):
    """
    Overlay showing:
      - Instant prediction (top left, small)
      - Hold progress bar (how full the deque is with the current gesture)
      - Confirmed label (large, centre, shown for ~1 second after confirmation)
    """
    h, w = frame.shape[:2]

    # --- dark top bar ---
    cv2.rectangle(frame, (0, 0), (w, 80), (20, 20, 20), -1)

    # Instant prediction
    cv2.putText(frame, f"Gesture: {instant_label}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    # Hold progress bar
    # Count how many of the last N frames match the current instant prediction
    if instant_label != NEUTRAL_GESTURE and len(hold_window) > 0:
        match_count = sum(1 for g in hold_window if g == instant_label)
        fill_frac = match_count / HOLD_FRAMES
        bar_x, bar_y, bar_w, bar_h = 10, 45, w - 20, 18
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (60, 60, 60), -1)
        filled_w = int(bar_w * fill_frac)
        bar_color = (0, 220, 0) if fill_frac >= 1.0 else (0, 150, 220)
        if filled_w > 0:
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + filled_w, bar_y + bar_h), bar_color, -1)
        cv2.putText(frame, f"hold {match_count}/{HOLD_FRAMES}",
                    (bar_x + 4, bar_y + 13),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    # Confirmed label — large centred text, fades after ~1 s
    if confirmed_label and time.time() < confirmed_until:
        text = f">> {confirmed_label} <<"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        tx = (w - tw) // 2
        ty = h // 2 + th // 2
        # shadow
        cv2.putText(frame, text, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 100), 3)

    cv2.putText(frame, "Q = quit",
                (w - 90, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)


def _load_dynamic_model():
    """Return a predict(seq: np.ndarray (SEQ_LEN, 42)) -> str callable."""
    import torch
    from src.train_lstm import GestureLSTM, HIDDEN_SIZE, NUM_LAYERS
    for path in (LSTM_PATH, LSTM_LABELS_PATH):
        if not os.path.exists(path):
            sys.exit(f"ERROR: {path} not found.\n"
                     "Run python -m src.train_lstm first.")
    labels = joblib.load(LSTM_LABELS_PATH)
    model  = GestureLSTM(input_size=42, hidden_size=HIDDEN_SIZE,
                         n_classes=len(labels), num_layers=NUM_LAYERS)
    model.load_state_dict(torch.load(LSTM_PATH, map_location="cpu", weights_only=True))
    model.eval()
    print(f"Loaded LSTM from {LSTM_PATH}")

    def _predict(seq: np.ndarray) -> str:
        with torch.no_grad():
            x = torch.tensor(seq[np.newaxis], dtype=torch.float32)
            logits = model(x)
        return labels[logits.argmax(1).item()]

    return _predict


def _draw_dynamic_hud(frame, instant_label: str, buffer_len: int,
                      cooldown_count: int, confirmed_label: str,
                      confirmed_until: float) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 80), (20, 20, 20), -1)

    cv2.putText(frame, f"[DYNAMIC]  Gesture: {instant_label}",
                (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    bar_x, bar_y, bar_w, bar_h = 10, 45, w - 20, 18
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                  (60, 60, 60), -1)
    fill_frac = min(buffer_len / SEQUENCE_LENGTH, 1.0)
    filled_w  = int(bar_w * fill_frac)

    if cooldown_count > 0:
        bar_color  = (180, 140, 0)   # amber = cooling down
        bar_label  = f"cooldown {cooldown_count}"
    else:
        bar_color  = (0, 220, 0) if fill_frac >= 1.0 else (0, 150, 220)
        bar_label  = f"buffer {buffer_len}/{SEQUENCE_LENGTH}"

    if filled_w > 0:
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + filled_w, bar_y + bar_h), bar_color, -1)
    cv2.putText(frame, bar_label, (bar_x + 4, bar_y + 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

    if confirmed_label and time.time() < confirmed_until:
        text = f">> {confirmed_label} <<"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.4, 3)
        tx, ty = (w - tw) // 2, h // 2 + th // 2
        cv2.putText(frame, text, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 4)
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 100), 3)

    cv2.putText(frame, "Q = quit",
                (w - 90, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 120, 120), 1)


def _run_dynamic() -> None:
    predict_fn = _load_dynamic_model()

    try:
        from src import controller
        _has_controller = True
        print("Controller loaded — gestures will trigger Windows actions.")
    except ImportError:
        _has_controller = False
        print("controller.py not found — confirmed gestures will print to terminal only.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Cannot open webcam.")

    print(f"Dynamic mode — LSTM sliding window ({SEQUENCE_LENGTH} frames). "
          f"Cooldown: {DYNAMIC_COOLDOWN_FRAMES} frames after each gesture.")
    print("Press Q in the video window to quit.\n")

    frame_buffer  = collections.deque(maxlen=SEQUENCE_LENGTH)
    cooldown_count = 0
    confirmed_label = ""
    confirmed_until = 0.0

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            vec = None
            if result.hand_landmarks:
                raw = result.hand_landmarks[0]
                _draw_hand(frame, raw)
                vec = normalize_landmarks(raw)

            # Always append to buffer (zero vec when no hand)
            frame_buffer.append(
                vec if vec is not None else np.zeros(42, dtype=np.float32)
            )

            instant_label = NEUTRAL_DYNAMIC
            if len(frame_buffer) == SEQUENCE_LENGTH:
                seq = np.array(frame_buffer, dtype=np.float32)
                instant_label = predict_fn(seq)

            # Cooldown ticks down every frame regardless of prediction
            if cooldown_count > 0:
                cooldown_count -= 1
            elif instant_label != NEUTRAL_DYNAMIC:
                confirmed_label = instant_label
                confirmed_until = time.time() + 1.2
                cooldown_count  = DYNAMIC_COOLDOWN_FRAMES
                print(f"CONFIRMED (dynamic): {confirmed_label}")
                if _has_controller:
                    controller.fire_dynamic_action(confirmed_label)

            _draw_dynamic_hud(frame, instant_label, len(frame_buffer),
                              cooldown_count, confirmed_label, confirmed_until)

            cv2.imshow("HandBoot — Dynamic Gesture Control (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


def main():
    _download_model()

    if MODE == "dynamic":
        _run_dynamic()
        return

    if MODE != "static":
        sys.exit(f"ERROR: unknown MODE '{MODE}' in config.py. Use 'static' or 'dynamic'.")

    predict_fn = _load_classifier()

    # Lazily import controller so Phase 4 works even before Phase 5 is written.
    # If controller.py doesn't exist yet, actions are printed to the terminal instead.
    try:
        from src import controller
        _has_controller = True
        print("Controller loaded — gestures will trigger Windows actions.")
    except ImportError:
        _has_controller = False
        print("controller.py not found — confirmed gestures will print to terminal only.")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Cannot open webcam.")

    print(f"Running — hold a gesture steady for {HOLD_FRAMES} frames to confirm it.")
    print("Press Q in the video window to quit.\n")

    # Rolling window: deque automatically drops oldest entry when full.
    hold_window = collections.deque(maxlen=HOLD_FRAMES)
    last_confirmed = None       # gesture that most recently fired
    confirmed_label = ""        # currently displayed confirmed label
    confirmed_until = 0.0       # wall-clock time to stop showing it

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            instant_label = NEUTRAL_GESTURE  # default when no hand visible
            raw_landmarks = None

            if result.hand_landmarks:
                raw_landmarks = result.hand_landmarks[0]
                _draw_hand(frame, raw_landmarks)

                vec = normalize_landmarks(raw_landmarks)
                if vec is not None:
                    instant_label = predict_fn(vec)

            # Continuous actions (cursor tracking) run every frame regardless
            # of whether the gesture has been "confirmed" yet.
            if _has_controller:
                controller.update_continuous(instant_label, raw_landmarks)

            # Returning to neutral resets the hold window AND clears last_confirmed
            # so the same gesture can fire again after a rest.
            if instant_label == NEUTRAL_GESTURE:
                hold_window.clear()
                last_confirmed = None
            else:
                hold_window.append(instant_label)

            # Check for confirmation: window is full AND all entries agree
            # AND it's not the same gesture we just fired (prevents repeat fires).
            if (
                len(hold_window) == HOLD_FRAMES
                and len(set(hold_window)) == 1
                and instant_label != last_confirmed
            ):
                confirmed_label = instant_label
                confirmed_until = time.time() + 1.2   # show for 1.2 s
                last_confirmed = instant_label
                print(f"CONFIRMED: {confirmed_label}")

                if _has_controller:
                    controller.fire_action(confirmed_label)

            _draw_hud(frame, instant_label, hold_window, confirmed_label, confirmed_until)

            cv2.imshow("HandBoot — Gesture Control (Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
