"""
Feature extraction: raw MediaPipe landmarks → normalized 42-float vector.

WHY NORMALIZE?
--------------
MediaPipe gives you (x, y, z) in screen-relative coordinates (0.0–1.0).
A "thumbs up" at the top-left of the frame and a "thumbs up" at the
bottom-right are the same gesture, but their raw coordinates look completely
different. A classifier trained on raw coordinates would fail the moment
your hand moves. Normalization solves this with two operations:

  1. Translate  — subtract the wrist (landmark 0) from every point.
                  After this, the wrist is always at (0, 0) regardless
                  of where on screen the hand sits.

  2. Scale      — divide by the wrist-to-middle-MCP distance (landmark 9).
                  That distance grows when your hand is close to the camera
                  and shrinks when it's far away. Dividing removes that
                  scaling effect, so the same gesture at different distances
                  maps to the same numbers.

WHY DROP Z?
-----------
MediaPipe estimates depth (z) from a single RGB image. It's a rough relative
guess, not a true depth measurement, and it's noisy. For static hand-pose
classification two coordinates per joint are reliable enough — the shape
of a gesture is mostly captured by the relative positions of joints in 2D.
Dropping z keeps the feature vector simple: 21 joints × 2 coords = 42 floats.

LANDMARK INDEX REFERENCE (useful when debugging):
  0  = Wrist
  4  = Thumb tip
  8  = Index tip
  9  = Middle MCP  ← used as scale reference
  12 = Middle tip
  16 = Ring tip
  20 = Pinky tip
"""

import numpy as np


def normalize_landmarks(landmarks):
    """
    Parameters
    ----------
    landmarks : list[NormalizedLandmark]
        One element of result.hand_landmarks from the MediaPipe Tasks API.
        Contains 21 NormalizedLandmark objects, each with .x, .y, .z
        (all 0.0–1.0 normalized to image dimensions by MediaPipe).

    Returns
    -------
    numpy.ndarray, shape (42,), dtype float32
        Normalized feature vector ready to feed into a classifier.
        Returns None if the scale reference is degenerate (hand too small).
    """
    # Build (21, 2) array — x and y only
    pts = np.array([[lm.x, lm.y] for lm in landmarks], dtype=np.float32)

    # Step 1: translate so wrist (landmark 0) is the origin
    pts -= pts[0]

    # Step 2: scale by wrist-to-middle-MCP distance
    # After the translation above, pts[9] IS the vector from wrist to middle MCP,
    # so its length is exactly the distance we want.
    scale = float(np.linalg.norm(pts[9]))
    if scale < 1e-6:
        # Degenerate: hand is basically a point (too small / detection error).
        # Returning None lets callers skip this frame safely.
        return None

    pts /= scale

    return pts.flatten()  # shape (42,)
