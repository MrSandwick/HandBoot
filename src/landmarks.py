# Phase 1 — Webcam feed with MediaPipe hand skeleton overlay.
# Downloads the landmarker model on first run, then draws 21-point skeletons live.
# Run: python -m src.landmarks   Press Q (in the video window) to quit.

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from src.config import HAND_CONNECTIONS, MODEL_PATH, MODEL_URL


# Download the hand landmarker model if it isn't already present.
def _download_model():
    os.makedirs("models", exist_ok=True)
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model (~5 MB) → {MODEL_PATH}")
        print("This happens once; subsequent runs skip this step.")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete.")


# Draw landmark dots and bone lines on frame in-place.
# frame: BGR ndarray; landmarks: 21 NormalizedLandmark objects with .x .y in [0,1].
def _draw_hand(frame, landmarks):
    h, w = frame.shape[:2]
    # Convert normalized [0,1] coordinates to pixel positions
    pts = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]

    # Draw bones first so dots appear on top
    for start_idx, end_idx in HAND_CONNECTIONS:
        cv2.line(frame, pts[start_idx], pts[end_idx], (0, 200, 0), 2)

    for x, y in pts:
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)


def main():
    _download_model()

    # VIDEO running mode: detect_for_video() with a monotonically increasing timestamp.
    # The model uses the timestamp for temporal tracking between frames.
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
        raise RuntimeError(
            "Cannot open webcam (device index 0). "
            "Check that it is connected and not in use by another app."
        )

    print("Phase 1 running — hold your hand up in frame.")
    print("Press Q (in the video window) to quit.")

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame — camera disconnected?")
                break

            # MediaPipe Tasks expects an mp.Image in SRGB format.
            # We convert from OpenCV's BGR first.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            # Timestamp must be in milliseconds and strictly increasing.
            timestamp_ms = int((time.time() - start_time) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            # result.hand_landmarks is a list of hands, each a list of 21
            # NormalizedLandmark objects. Empty list = no hand detected.
            if result.hand_landmarks:
                for hand_landmarks in result.hand_landmarks:
                    _draw_hand(frame, hand_landmarks)

                cv2.putText(
                    frame,
                    f"Landmarks: {len(result.hand_landmarks[0])}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
            else:
                cv2.putText(
                    frame,
                    "No hand detected",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )

            cv2.imshow("HandBoot — Phase 1 (press Q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
