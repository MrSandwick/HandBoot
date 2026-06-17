# Feature extraction: raw MediaPipe landmarks → normalized 42-float vector.
# Translates to wrist origin and scales by wrist-to-middle-MCP distance (landmark 9).
# Drops z (noisy single-image depth estimate); 21 joints × 2 coords = 42 floats.

import numpy as np


# landmarks: 21 NormalizedLandmark objects (.x, .y, .z in [0,1]).
# Returns float32 array shape (42,) — wrist-centered, scale-normalized.
# Returns None if the hand is too small (degenerate detection).
def normalize_landmarks(landmarks):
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
