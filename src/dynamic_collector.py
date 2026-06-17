"""
Dynamic gesture data collector.

Run: python -m src.dynamic_collector

Press 1–5 to select a gesture label, then press SPACE to record a
SEQUENCE_LENGTH-frame sample. Each sample is saved as a (SEQUENCE_LENGTH, 42)
float32 array to data/dynamic/<label>/XXXX.npy.

Collection tips
---------------
- Aim for 30–50 samples per class.
- Collect at least as many 'neutral' samples as your largest motion class.
  Neutral should cover: idle hand, small drifts, pauses between gestures.
- Vary motion speed, starting position, and hand distance from camera to
  build a diverse dataset.
- Each sample captures ~1 second of motion. Start your gesture immediately
  when you press SPACE.
"""

import os
import sys
import time
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.config import (
    DYNAMIC_GESTURE_LABELS,
    HAND_CONNECTIONS,
    MODEL_PATH,
    MODEL_URL,
    SEQUENCE_LENGTH,
)
from src.features import normalize_landmarks

DYNAMIC_DATA_DIR = os.path.join("data", "dynamic")


def _download_model() -> None:
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model → {MODEL_PATH}")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


def _draw_hand(frame, landmarks) -> None:
    h, w = frame.shape[:2]
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], (0, 200, 0), 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def _count_samples(label: str) -> int:
    d = os.path.join(DYNAMIC_DATA_DIR, label)
    if not os.path.isdir(d):
        return 0
    return sum(1 for f in os.listdir(d) if f.endswith(".npy"))


def _save_sample(label: str, sequence: np.ndarray) -> str:
    label_dir = os.path.join(DYNAMIC_DATA_DIR, label)
    os.makedirs(label_dir, exist_ok=True)
    n = _count_samples(label)
    path = os.path.join(label_dir, f"{n:04d}.npy")
    np.save(path, sequence)
    return path


def _draw_hud(
    frame,
    selected_idx: int | None,
    recording: bool,
    rec_count: int,
    flash_msg: str,
    flash_until: float,
) -> None:
    h, w = frame.shape[:2]
    cv2.rectangle(frame, (0, 0), (w, 95), (20, 20, 20), -1)

    # Per-label sample counts
    counts = "  ".join(
        f"{i+1}:{lbl}({_count_samples(lbl)})"
        for i, lbl in enumerate(DYNAMIC_GESTURE_LABELS)
    )
    cv2.putText(frame, counts, (8, 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (160, 160, 160), 1)

    # Selected label + instructions
    sel = DYNAMIC_GESTURE_LABELS[selected_idx] if selected_idx is not None else "—"
    cv2.putText(frame, f"Selected: {sel}   SPACE=record  Q=quit",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 200, 200), 1)

    # Recording progress bar
    bar_x, bar_y, bar_w, bar_h = 8, 58, w - 16, 20
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    if recording:
        filled = int(bar_w * rec_count / SEQUENCE_LENGTH)
        if filled > 0:
            cv2.rectangle(frame, (bar_x, bar_y),
                          (bar_x + filled, bar_y + bar_h), (0, 80, 220), -1)
        cv2.putText(frame, f"RECORDING  {rec_count}/{SEQUENCE_LENGTH}",
                    (bar_x + 4, bar_y + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 255, 255), 1)

    # Saved flash
    if flash_msg and time.time() < flash_until:
        (tw, th), _ = cv2.getTextSize(flash_msg, cv2.FONT_HERSHEY_SIMPLEX, 1.1, 3)
        tx, ty = (w - tw) // 2, h // 2 + th // 2
        cv2.putText(frame, flash_msg, (tx + 2, ty + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 0, 0), 4)
        cv2.putText(frame, flash_msg, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 100), 3)


def main() -> None:
    _download_model()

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

    print("Dynamic gesture collector")
    print(f"  Sequence length: {SEQUENCE_LENGTH} frames  (~1 s at 30 fps)")
    print(f"  Data directory : {DYNAMIC_DATA_DIR}")
    print()
    for i, lbl in enumerate(DYNAMIC_GESTURE_LABELS):
        print(f"  {i+1}: {lbl}")
    print()
    print("  Press a number key to select a label, SPACE to start recording.")
    print("  Press Q to quit.\n")

    selected_idx: int | None = None
    recording = False
    buffer: list[np.ndarray] = []
    flash_msg = ""
    flash_until = 0.0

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

            # Append to buffer during recording (zero vector if no hand detected)
            if recording:
                buffer.append(vec if vec is not None else np.zeros(42, dtype=np.float32))
                if len(buffer) >= SEQUENCE_LENGTH:
                    seq = np.array(buffer, dtype=np.float32)
                    label = DYNAMIC_GESTURE_LABELS[selected_idx]
                    path = _save_sample(label, seq)
                    n = _count_samples(label)
                    flash_msg = f"Saved  {label}  #{n}"
                    flash_until = time.time() + 1.5
                    print(f"Saved → {path}  (total: {n})")
                    recording = False
                    buffer = []

            _draw_hud(frame, selected_idx, recording, len(buffer), flash_msg, flash_until)

            cv2.imshow("HandBoot — Dynamic Collector (Q to quit)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
            elif ord("1") <= key < ord("1") + len(DYNAMIC_GESTURE_LABELS):
                selected_idx = key - ord("1")
                print(f"Selected: {DYNAMIC_GESTURE_LABELS[selected_idx]}")
            elif key == ord(" ") and selected_idx is not None and not recording:
                recording = True
                buffer = []
                print(f"Recording '{DYNAMIC_GESTURE_LABELS[selected_idx]}' "
                      f"({SEQUENCE_LENGTH} frames)...")

    cap.release()
    cv2.destroyAllWindows()

    print("\nFinal sample totals:")
    for lbl in DYNAMIC_GESTURE_LABELS:
        n = _count_samples(lbl)
        print(f"  {lbl:14s}  {n:4d}  {'█' * n}")


if __name__ == "__main__":
    main()
