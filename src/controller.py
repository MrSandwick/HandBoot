"""
Phase 5 — Windows action dispatcher.

This module is the only place that knows about Windows-specific APIs.
Everything else (recognizer, config) stays platform-neutral.

Two entry points called by recognizer.py:

  fire_action(gesture)
      Called ONCE when a gesture is confirmed (hold threshold met).
      Used for discrete one-shot actions: play/pause, click, Alt+Tab, volume.

  update_continuous(gesture, raw_landmarks)
      Called EVERY FRAME with the current instant prediction and the raw
      (un-normalized) MediaPipe landmarks.
      Used for continuous actions: cursor movement tracks the index fingertip
      position in real time, before and after confirmation.

To remap a gesture: change GESTURE_ACTIONS in config.py.
To add a new action: add an elif branch to _dispatch() below.

WINDOWS-SPECIFIC NOTES
-----------------------
- pycaw uses the Windows COM / WASAPI audio API. It will not run on Linux/macOS.
- pyautogui FAILSAFE is left enabled (default): moving the physical mouse to
  the absolute top-left corner (0, 0) of the screen raises FailSafeException
  and stops the app. This is intentional — it's your emergency stop.
- pyautogui.PAUSE is set to 0 so cursor movement isn't throttled by the
  default 0.1 s inter-call delay.
"""

import pyautogui

from src.config import DYNAMIC_GESTURE_ACTIONS, GESTURE_ACTIONS

# Disable the automatic 0.1 s pause pyautogui inserts between every call.
# Without this, moveTo() at 30 fps would lag badly.
pyautogui.PAUSE = 0

# How much to change volume per confirmed gesture (0.0–1.0 scalar).
VOLUME_STEP = 0.05

# Whether to mirror the x-axis for cursor movement.
# Most webcam feeds appear mirrored, so True makes movement feel natural
# (move hand right → cursor goes right on screen).
MIRROR_CURSOR = True

# --- Volume interface (lazy-loaded to avoid crashing if comtypes/pycaw
#     have a compatibility issue with the current Python version) ------------
_vol = None
_volume_available = False

def _init_volume():
    global _vol, _volume_available
    if _volume_available:
        return True
    try:
        from ctypes import cast, POINTER
        from comtypes import CLSCTX_ALL
        from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume
        device = AudioUtilities.GetSpeakers()
        # pycaw 20251023+ wraps the COM device in an AudioDevice object;
        # older versions return the raw COM pointer directly.
        raw_dev = getattr(device, '_dev', device)
        interface = raw_dev.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        _vol = cast(interface, POINTER(IAudioEndpointVolume))
        _volume_available = True
    except Exception as e:
        print(f"[controller] Volume control unavailable: {e}")
        _volume_available = False
    return _volume_available


# ---------------------------------------------------------------------------

def fire_action(gesture: str) -> None:
    """Dispatch the static gesture action. Called once per hold-to-confirm."""
    action = GESTURE_ACTIONS.get(gesture, "none")
    _dispatch(action)


def fire_dynamic_action(gesture: str) -> None:
    """Dispatch the dynamic gesture action. Called once per LSTM confirmation."""
    action = DYNAMIC_GESTURE_ACTIONS.get(gesture, "none")
    _dispatch(action)


def update_continuous(gesture: str, raw_landmarks) -> None:
    """
    Called every frame. Handles gestures that need per-frame updates.
    Currently only cursor_move (index_up) uses this path.

    Parameters
    ----------
    gesture : str
        The current instant (per-frame) prediction — NOT the confirmed label.
    raw_landmarks : list[NormalizedLandmark] | None
        The raw MediaPipe landmarks for this frame (x, y in 0–1 screen space).
        None when no hand is detected.
    """
    if GESTURE_ACTIONS.get(gesture) == "cursor_move" and raw_landmarks is not None:
        _move_cursor(raw_landmarks)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _dispatch(action: str) -> None:
    if action == "none":
        return

    elif action == "media_play_pause":
        # 'playpause' is the virtual key for the media Play/Pause button.
        # Works with most media players (Spotify, Windows Media Player,
        # browsers, VLC) that register the global media key.
        pyautogui.press("playpause")
        print(f"  → play/pause")

    elif action == "mouse_click":
        # Click at the current cursor position (wherever index_up moved it).
        pyautogui.click()
        print(f"  → click")

    elif action == "volume_up":
        _adjust_volume(+VOLUME_STEP)

    elif action == "volume_down":
        _adjust_volume(-VOLUME_STEP)

    elif action == "alt_tab":
        pyautogui.hotkey("alt", "tab")
        print(f"  → alt+tab")

    elif action == "cursor_move":
        # cursor_move is continuous — handled in update_continuous(), not here.
        pass

    elif action == "prev_track":
        pyautogui.press("prevtrack")
        print("  → previous track")

    elif action == "next_track":
        pyautogui.press("nexttrack")
        print("  → next track")

    elif action == "open_settings":
        pyautogui.hotkey("win", "i")
        print("  → Windows Settings (Win+I)")

    elif action == "show_desktop":
        pyautogui.hotkey("win", "d")
        print("  → show desktop (Win+D)")

    else:
        print(f"  [controller] Unknown action: {action!r}")


def _adjust_volume(delta: float) -> None:
    if not _init_volume():
        print("  [controller] Volume control not available.")
        return
    current = _vol.GetMasterVolumeLevelScalar()
    new_vol = max(0.0, min(1.0, current + delta))
    _vol.SetMasterVolumeLevelScalar(new_vol, None)
    direction = "up" if delta > 0 else "down"
    print(f"  → volume {direction} ({new_vol:.0%})")


def _move_cursor(landmarks) -> None:
    """
    Map the index fingertip (landmark 8) to screen coordinates and move there.

    Landmarks have x, y in [0, 1] relative to the frame dimensions.
    We map directly to screen pixels. If MIRROR_CURSOR is True, we flip x
    so that moving your hand right moves the cursor right (natural feel).
    """
    tip = landmarks[8]   # index fingertip
    screen_w, screen_h = pyautogui.size()

    x = (1.0 - tip.x) * screen_w if MIRROR_CURSOR else tip.x * screen_w
    y = tip.y * screen_h

    # failSafe=False per-call so a glitchy frame doesn't abort the app;
    # the global FAILSAFE corner (0,0) still works.
    pyautogui.moveTo(int(x), int(y), duration=0, _pause=False)
