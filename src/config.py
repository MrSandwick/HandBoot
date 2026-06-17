"""
Central configuration — imported by every other module.

To add a new gesture:
  1. Append its name to GESTURE_LABELS.
  2. Add an entry to GESTURE_ACTIONS.
  3. Collect training samples with collector.py and retrain.
  Nothing else needs to change.
"""

import os

# ---------------------------------------------------------------------------
# MediaPipe model
# ---------------------------------------------------------------------------
MODEL_PATH = os.path.join("models", "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# ---------------------------------------------------------------------------
# Hand skeleton — which landmark indices connect as "bones".
# Shared by landmarks.py, collector.py, and recognizer.py.
# ---------------------------------------------------------------------------
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index finger
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle finger
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring finger
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                    # palm outer edge
]

# ---------------------------------------------------------------------------
# Gesture labels
# Order matters: number keys 1–N in the collector map to this list in order.
# "fist" is index 0 / key 1 and is the neutral (do-nothing) resting state.
# ---------------------------------------------------------------------------
GESTURE_LABELS = [
    "fist",        # neutral resting state — no action
    "open_palm",   # play / pause media
    "index_up",    # move cursor (continuous while held)
    "pinch",       # mouse click
    "thumb_up",    # volume up
    "thumb_down",  # volume down
    "peace",       # Alt+Tab (switch app)
]

# ---------------------------------------------------------------------------
# Hold-to-confirm threshold
# An action fires only after this many consecutive frames predict the same
# non-neutral gesture. At ~30 fps, 15 frames ≈ 0.5 seconds.
# Increase to reduce false triggers; decrease for faster response.
# ---------------------------------------------------------------------------
HOLD_FRAMES = 15

# ---------------------------------------------------------------------------
# Gesture → Windows action mapping (used by controller.py in Phase 5)
# Values are string tags that controller.py dispatches on.
# Remapping a gesture = changing one value here.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Active classifier — switch between "knn" and "mlp".
# Recognizer loads the corresponding saved model from models/.
# ---------------------------------------------------------------------------
CLASSIFIER = "mlp"

GESTURE_ACTIONS = {
    "fist":       "none",
    "open_palm":  "media_play_pause",
    "index_up":   "cursor_move",
    "pinch":      "mouse_click",
    "thumb_up":   "volume_up",
    "thumb_down": "volume_down",
    "peace":      "alt_tab",
}

# ---------------------------------------------------------------------------
# Dynamic gesture labels
# "neutral" is index 0 — the resting state (no motion / small drift).
# Number keys 1–N in dynamic_collector map to this list in order.
# ---------------------------------------------------------------------------
DYNAMIC_GESTURE_LABELS = [
    "neutral",       # resting — no action
    "swipe_left",    # previous track
    "swipe_right",   # next track
    "circle",        # open Windows Settings (Win+I)
    "wave",          # show desktop (Win+D)
]

# ---------------------------------------------------------------------------
# Dynamic gesture → Windows action mapping
# ---------------------------------------------------------------------------
DYNAMIC_GESTURE_ACTIONS = {
    "neutral":     "none",
    "swipe_left":  "prev_track",
    "swipe_right": "next_track",
    "circle":      "open_settings",
    "wave":        "show_desktop",
}

# ---------------------------------------------------------------------------
# Sequence settings
# Frames captured per dynamic sample. At ~30 fps, 30 frames ≈ 1 second.
# Must match between collection and inference — change only before retraining.
# ---------------------------------------------------------------------------
SEQUENCE_LENGTH = 30

# ---------------------------------------------------------------------------
# Recognition mode
# "static"  — KNN/MLP on single frames (existing behaviour).
# "dynamic" — LSTM on a rolling window of SEQUENCE_LENGTH frames.
# ---------------------------------------------------------------------------
MODE = "static"

# ---------------------------------------------------------------------------
# Dynamic-mode cooldown
# Frames to suppress new predictions after a dynamic gesture fires.
# Prevents the sliding window from retriggering as it advances past the motion.
# ---------------------------------------------------------------------------
DYNAMIC_COOLDOWN_FRAMES = 20
