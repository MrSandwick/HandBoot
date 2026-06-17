"""
Phase 2 — Labeled gesture data collection.

Run: python -m src.collector

HOW IT WORKS
------------
The webcam runs with the same MediaPipe pipeline as Phase 1. You pick the
current gesture label with number keys, hold the gesture steady, and press
SPACE to capture. Each capture:
  1. Grabs the current frame's 21 landmarks.
  2. Runs them through normalize_landmarks() → 42-float feature vector.
  3. Appends one row  (label, f0, f1, …, f41)  to data/gestures.csv.

The file is opened in append mode, so you can collect in multiple sessions
without losing previous data.

HOW MANY SAMPLES TO COLLECT
----------------------------
Aim for at least 50 samples per gesture (100+ for better accuracy).
Vary: where your hand sits on screen, how far from the camera, slight
rotations. The more diverse the samples, the better the classifier
generalises to your natural movements during real use.

CONTROLS
--------
  1–7   Switch active gesture label (shown in the top bar)
  SPACE  Capture one sample of the current gesture
  Q      Quit and print a summary of collected counts
"""

import csv
import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.config import GESTURE_LABELS, HAND_CONNECTIONS, MODEL_PATH, MODEL_URL
from src.features import normalize_landmarks

DATA_PATH = os.path.join("data", "gestures.csv")
CSV_HEADER = ["label"] + [f"f{i}" for i in range(42)]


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


def _draw_hud(frame, current_label, counts, flash):
    """Status bar at top + key hints at bottom."""
    h, w = frame.shape[:2]

    bar_color = (0, 160, 0) if flash else (30, 30, 30)
    cv2.rectangle(frame, (0, 0), (w, 95), bar_color, -1)

    cv2.putText(
        frame,
        f"Label: {current_label}    [SPACE = capture    Q = quit]",
        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
    )

    count_str = "  ".join(
        f"{label}:{counts.get(label, 0)}" for label in GESTURE_LABELS
    )
    cv2.putText(
        frame, count_str,
        (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (200, 200, 200), 1,
    )

    hints = "  ".join(
        f"{i + 1}={label}" for i, label in enumerate(GESTURE_LABELS)
    )
    cv2.putText(
        frame, hints,
        (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1,
    )


def _load_existing_counts():
    """Count how many samples already exist per label in the CSV file."""
    counts = {label: 0 for label in GESTURE_LABELS}
    if not os.path.exists(DATA_PATH):
        return counts
    with open(DATA_PATH, newline="") as f:
        for row in csv.DictReader(f):
            label = row.get("label", "")
            if label in counts:
                counts[label] += 1
    return counts


def main():
    _download_model()
    os.makedirs("data", exist_ok=True)

    # Append mode: multiple collection sessions accumulate into one file.
    file_exists = os.path.exists(DATA_PATH)
    csv_file = open(DATA_PATH, "a", newline="")
    writer = csv.writer(csv_file)
    if not file_exists:
        writer.writerow(CSV_HEADER)  # write header only on first creation

    counts = _load_existing_counts()
    current_label = GESTURE_LABELS[0]
    flash_until = 0.0  # wall-clock time when the green capture flash expires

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
        csv_file.close()
        raise RuntimeError("Cannot open webcam.")

    print("Phase 2 — Data Collection")
    print(f"Gestures: {', '.join(GESTURE_LABELS)}")
    print("Keys 1–7 to select label, SPACE to capture, Q to quit.\n")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_time = time.time()
        current_landmarks = None

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            current_landmarks = None
            if result.hand_landmarks:
                for hand_lms in result.hand_landmarks:
                    _draw_hand(frame, hand_lms)
                current_landmarks = result.hand_landmarks[0]

            _draw_hud(frame, current_label, counts, flash=time.time() < flash_until)

            cv2.imshow("HandBoot — Phase 2: Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            # Number keys switch the active label
            if ord("1") <= key <= ord(str(len(GESTURE_LABELS))):
                current_label = GESTURE_LABELS[key - ord("1")]
                print(f"Switched to: {current_label}")

            elif key == ord(" "):
                if current_landmarks is None:
                    print("  No hand detected — bring your hand into frame first.")
                else:
                    vec = normalize_landmarks(current_landmarks)
                    if vec is None:
                        print("  Hand too small or degenerate — try again.")
                    else:
                        writer.writerow([current_label] + vec.tolist())
                        csv_file.flush()
                        counts[current_label] = counts.get(current_label, 0) + 1
                        flash_until = time.time() + 0.15  # 150 ms green flash
                        print(f"  Captured '{current_label}' #{counts[current_label]}")

            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    csv_file.close()

    print("\nCollection session complete. Totals:")
    for label in GESTURE_LABELS:
        bar = "█" * counts.get(label, 0)
        print(f"  {label:12s} {counts.get(label, 0):4d}  {bar}")
    print(f"\nData saved to {DATA_PATH}")


if __name__ == "__main__":
    main()
