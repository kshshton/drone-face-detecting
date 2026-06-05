"""
Hand Navigator  –  OpenCV + MediaPipe (Tasks API)
==================================================================
Controls a drone purely through hand gestures detected by the webcam.

Gestures & Commands
--------------------
  Open palm (1 hand visible):
    • The palm-centre position in the frame drives navigation:
        LEFT     – palm centre is left  of the horizontal dead zone
        RIGHT    – palm centre is right of the horizontal dead zone
        UP       – palm centre is above the vertical dead zone
        DOWN     – palm centre is below the vertical dead zone
        HOLD     – palm is in the central dead zone (both axes)

  One fist (1 hand, fingers closed):
    • STOP – drone ignores all movement commands

  Two hands (first hand open in neutral zone):
    • Second hand fist     – HOLD (depth freeze)
    • Second hand up       – BACKWARD
    • Second hand down     – FORWARD
    • Second hand left/right – ROTATE LEFT / RIGHT

  Two fists (both hands closed at the same time):
    • LAND – drone lands; application quits

Open-palm heuristic
--------------------
    All four fingers (index → pinky) extended (tip.y < mcp.y) and
    the thumb tip farther from the wrist than the IP joint.
    Requires ≥ OPEN_PALM_MIN_FINGERS out of 5 digits to be extended.

Fist heuristic
--------------
    The opposite: fewer than FIST_MAX_FINGERS fingers extended.

Requirements:
    pip install opencv-python numpy mediapipe

Usage:
    python computer_vision/hand_navigator.py
"""

import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from djitellopy import Tello
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


# ── Config ───────────────────────────────────────────────────────────────────
CAMERA_INDEX = 0          # 0 = built-in webcam
DRONE_SPEED = 30          # Default flight speed (0-100)

# MediaPipe confidence thresholds
MP_DETECTION_CONFIDENCE = 0.75
MP_TRACKING_CONFIDENCE  = 0.60

# How many fingers (out of 5) must be extended to count as an open palm
OPEN_PALM_MIN_FINGERS = 4
# How many fingers may be extended and still count as a fist
FIST_MAX_FINGERS = 1

# Dead-zone fractions (of frame width / height) around the frame centre
# Inside this zone → HOLD (no directional command issued)
CENTRE_DEAD_ZONE_H = 0.15   # horizontal  (left / right)
CENTRE_DEAD_ZONE_V = 0.15   # vertical    (up / down)

# Gesture debounce: a gesture must be consistently detected for this many
# consecutive frames before it becomes the active command (reduces flicker)
DEBOUNCE_FRAMES = 4

# How many frames both-fist must hold before triggering LAND (safety lock)
LAND_CONFIRM_FRAMES = 12

# MediaPipe HandLandmarker model (auto-downloaded on first run)
MP_MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MP_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
# ─────────────────────────────────────────────────────────────────────────────


# ── Landmark index constants ──────────────────────────────────────────────────
_WRIST      = 0
_THUMB_TIP  = 4
_THUMB_IP   = 3
_FINGERTIP_IDS  = [4, 8, 12, 16, 20]   # thumb, index, middle, ring, pinky tips
_FINGER_MCP_IDS = [2, 5,  9, 13, 17]   # corresponding base / MCP joints

# Skeleton connections for manual drawing
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),          # thumb
    (0,5),(5,6),(6,7),(7,8),          # index
    (0,9),(9,10),(10,11),(11,12),     # middle
    (0,13),(13,14),(14,15),(15,16),   # ring
    (0,17),(17,18),(18,19),(19,20),   # pinky
    (5,9),(9,13),(13,17),             # palm knuckles
]


# ── MediaPipe model helpers ───────────────────────────────────────────────────

def ensure_model() -> str:
    """Download hand_landmarker.task if not present. Returns path as str."""
    if not MP_MODEL_PATH.exists():
        print(f"[INFO] Downloading MediaPipe hand model → {MP_MODEL_PATH}")
        urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
        print("[INFO] Download complete.")
    return str(MP_MODEL_PATH)


def build_hand_detector() -> mp_vision.HandLandmarker:
    """Create a HandLandmarker in VIDEO mode (frame-by-frame processing)."""
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,                                    # need both hands for LAND
        min_hand_detection_confidence=MP_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MP_TRACKING_CONFIDENCE,
        min_tracking_confidence=MP_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


# ── Gesture classifiers ───────────────────────────────────────────────────────

def count_extended_fingers(landmarks: list) -> int:
    """
    Count how many digits are extended.

    landmarks: list[NormalizedLandmark] (index 0–20, Tasks API format).
    Strategy:
      - Fingers 1-4 (index → pinky): extended when tip.y < mcp.y
        (tip is higher in the image = smaller y in normalised coords)
      - Thumb: tip farther from wrist along x-axis than the IP joint
    Returns an integer in [0, 5].
    """
    extended = 0

    # Thumb
    wrist_x = landmarks[_WRIST].x
    if abs(landmarks[_THUMB_TIP].x - wrist_x) > abs(landmarks[_THUMB_IP].x - wrist_x):
        extended += 1

    # Index → Pinky
    for tip_id, mcp_id in zip(_FINGERTIP_IDS[1:], _FINGER_MCP_IDS[1:]):
        if landmarks[tip_id].y < landmarks[mcp_id].y:
            extended += 1

    return extended


def classify_hand(landmarks: list) -> str:
    """
    Return 'palm' | 'fist' for a single detected hand.
    """
    n = count_extended_fingers(landmarks)
    if n >= OPEN_PALM_MIN_FINGERS:
        return "palm"
    if n <= FIST_MAX_FINGERS:
        return "fist"
    return "other"   # in-between (transitioning)


def palm_centre(landmarks: list, frame_w: int, frame_h: int) -> tuple[int, int]:
    """
    Return the pixel (cx, cy) of the palm centroid (average of all 21 landmarks).
    """
    xs = sum(lm.x for lm in landmarks) / len(landmarks)
    ys = sum(lm.y for lm in landmarks) / len(landmarks)
    return int(xs * frame_w), int(ys * frame_h)


# ── Navigation logic ──────────────────────────────────────────────────────────

def compute_direction(cx: int, cy: int, frame_w: int, frame_h: int) -> str:
    """
    Map palm position to a directional command.
    Priority: if displaced both horizontally AND vertically the axis with
    the larger relative offset wins.

    Returns: 'LEFT' | 'RIGHT' | 'UP' | 'DOWN' | 'HOLD'
    """
    h_offset = (cx - frame_w / 2) / frame_w   # negative = left
    v_offset = (cy - frame_h / 2) / frame_h   # negative = up

    h_triggered = abs(h_offset) > CENTRE_DEAD_ZONE_H
    v_triggered = abs(v_offset) > CENTRE_DEAD_ZONE_V

    if not h_triggered and not v_triggered:
        return "HOLD"

    # Dominant axis
    if abs(h_offset) >= abs(v_offset) and h_triggered:
        return "LEFT" if h_offset < 0 else "RIGHT"
    if v_triggered:
        return "UP" if v_offset < 0 else "DOWN"

    return "HOLD"


# ── Drawing helpers ───────────────────────────────────────────────────────────

_GESTURE_COLORS = {
    "palm":  (0, 220, 80),    # green
    "fist":  (0, 60, 255),    # red
    "other": (0, 180, 255),   # amber
}


def draw_hand_landmarks(frame, landmarks: list, gesture: str):
    """Draw the hand skeleton on *frame* with a colour coded by gesture."""
    fh, fw = frame.shape[:2]
    color = _GESTURE_COLORS.get(gesture, (200, 200, 200))

    pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]

    for a, b in _HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)


def draw_crosshair(frame, cx: int, cy: int, color):
    """Draw a small crosshair at (cx, cy)."""
    size = 14
    cv2.line(frame, (cx - size, cy), (cx + size, cy), color, 2, cv2.LINE_AA)
    cv2.line(frame, (cx, cy - size), (cx, cy + size), color, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 5, color, -1)


def draw_dead_zone(frame):
    """Draw a faint rectangle showing the central dead zone."""
    fh, fw = frame.shape[:2]
    dw = int(fw * CENTRE_DEAD_ZONE_H)
    dh = int(fh * CENTRE_DEAD_ZONE_V)
    cx, cy = fw // 2, fh // 2
    cv2.rectangle(
        frame,
        (cx - dw, cy - dh), (cx + dw, cy + dh),
        (60, 60, 60), 1,
    )


def draw_direction_arrow(frame, direction: str):
    """Draw a simple arrow on the frame to visualise the current direction."""
    fh, fw = frame.shape[:2]
    cx, cy = fw // 2, fh // 2
    arrow_len = 60
    color = (50, 220, 255)

    offsets = {
        "LEFT":  (-arrow_len, 0),
        "RIGHT": ( arrow_len, 0),
        "UP":    (0, -arrow_len),
        "DOWN":  (0,  arrow_len),
        "FORWARD": (0, -arrow_len),
        "BACKWARD": (0, arrow_len),
        "ROTATE_LEFT": (-arrow_len, 0),
        "ROTATE_RIGHT": (arrow_len, 0),
    }
    if direction not in offsets:
        return

    dx, dy = offsets[direction]
    
    if direction in ("FORWARD", "BACKWARD", "ROTATE_LEFT", "ROTATE_RIGHT"):
        depth_color = (0, 255, 100) if direction in ("FORWARD", "BACKWARD") else (255, 0, 255)
        cv2.arrowedLine(
            frame,
            (cx, cy), (cx + dx, cy + dy),
            depth_color, 4, cv2.LINE_AA, tipLength=0.4,
        )
        if direction == "FORWARD": label = "FWD"
        elif direction == "BACKWARD": label = "BWD"
        elif direction == "ROTATE_LEFT": label = "ROT-L"
        else: label = "ROT-R"
        
        # Adjust text position
        ty = cy + dy // 2
        if direction in ("ROTATE_LEFT", "ROTATE_RIGHT"):
            ty = cy - 15
            tx = cx + dx // 2 - 20
        else:
            tx = cx + 15
        cv2.putText(frame, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.7, depth_color, 2, cv2.LINE_AA)
    else:
        cv2.arrowedLine(
            frame,
            (cx, cy), (cx + dx, cy + dy),
            color, 3, cv2.LINE_AA, tipLength=0.35,
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("  Hand Navigator  (gesture-only drone control)")
    print("=" * 60)
    print()
    print("  Open palm          → navigate (LEFT / RIGHT / UP / DOWN)")
    print("  1 Palm (neutral) + 2nd hand (up/down) → BACKWARD / FORWARD")
    print("  1 Palm (neutral) + 2nd hand (left/right) → ROTATE LEFT / RIGHT")
    print("  1 Palm (neutral) + 2nd hand (fist)    → HOLD")
    print("  One fist           → STOP (freeze)")
    print("  Two fists          → LAND + quit")
    print("  Note: Drone takes off automatically on script launch!")
    print()

    print("[INFO] Initialising Tello...")
    tello = Tello()
    is_flying = False
    try:
        tello.connect()
        print(f"[INFO] Tello Battery: {tello.get_battery()}%")
        print("[INFO] Automatic takeoff initiated...")
        tello.takeoff()
        is_flying = True
        print("[INFO] Starting drone video stream...")
        tello.streamon()
        # The Tello stream UDP port is usually 11111
        cap = cv2.VideoCapture(f"udp://@0.0.0.0:{tello.VS_UDP_PORT}", cv2.CAP_FFMPEG)
    except Exception as e:
        print(f"[ERROR] Could not connect to Tello: {e}")
        print("[INFO] Running in mock mode (no drone).")
        tello = None
        cap = cv2.VideoCapture(CAMERA_INDEX)
        
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera. "
            "Make sure drone is connected or CAMERA_INDEX is correct."
        )

    hand_detector = build_hand_detector()

    frame_timestamp_ms = 0
    prev_command       = ""

    # Rolling gesture history for debounce
    gesture_history: deque[str] = deque(maxlen=DEBOUNCE_FRAMES)

    # Safety counter for two-fist LAND confirmation
    land_counter = 0

    while True:
        ret, frame = cap.read()
            
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)   # mirror so left/right feel natural
        fh, fw = frame.shape[:2]

        # ── 1. Run MediaPipe hand detection ───────────────────────────────────
        rgb      = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_timestamp_ms += 33   # ~30 fps; must be monotonically increasing
        result = hand_detector.detect_for_video(mp_image, frame_timestamp_ms)

        # ── 2. Classify each detected hand ────────────────────────────────────
        hand_gestures: list[str] = []     # 'palm' | 'fist' | 'other' per hand
        hand_centres:  list[tuple] = []   # (cx, cy) per hand

        for lm_list in result.hand_landmarks:
            gesture = classify_hand(lm_list)
            hand_gestures.append(gesture)
            hand_centres.append(palm_centre(lm_list, fw, fh))
            draw_hand_landmarks(frame, lm_list, gesture)

        # ── 3. Determine raw command from gesture state ────────────────────────
        n_hands = len(hand_gestures)
        n_fists = hand_gestures.count("fist")
        n_palms = hand_gestures.count("palm")

        if n_hands == 2 and n_fists == 2:
            raw_command = "TWO_FISTS"
        elif n_hands == 2 and n_palms >= 1:
            # We have two hands, check if one is an anchor in the neutral zone
            anchor_idx = -1
            for i, gesture in enumerate(hand_gestures):
                if gesture == "palm":
                    cx, cy = hand_centres[i]
                    if compute_direction(cx, cy, fw, fh) == "HOLD":
                        anchor_idx = i
                        break
            
            if anchor_idx != -1:
                # We have an anchor hand in the dead zone
                other_idx = 1 - anchor_idx
                other_gesture = hand_gestures[other_idx]
                other_cx, other_cy = hand_centres[other_idx]
                
                # Draw crosshair for the anchor hand
                draw_crosshair(frame, hand_centres[anchor_idx][0], hand_centres[anchor_idx][1], _GESTURE_COLORS["palm"])
                
                if other_gesture == "fist":
                    raw_command = "HOLD"
                else:
                    h_offset = (other_cx - fw / 2) / fw
                    v_offset = (other_cy - fh / 2) / fh
                    
                    h_triggered = abs(h_offset) > CENTRE_DEAD_ZONE_H
                    v_triggered = abs(v_offset) > CENTRE_DEAD_ZONE_V
                    
                    if not h_triggered and not v_triggered:
                        raw_command = "HOLD"
                    elif abs(h_offset) >= abs(v_offset) and h_triggered:
                        raw_command = "ROTATE_LEFT" if h_offset < 0 else "ROTATE_RIGHT"
                    elif v_triggered:
                        raw_command = "BACKWARD" if v_offset < 0 else "FORWARD"
                    
                    # Draw crosshair for the second hand
                    draw_crosshair(frame, other_cx, other_cy, (255, 100, 255))
            else:
                # No anchor hand in the neutral zone, fallback to normal navigation
                palm_idx = hand_gestures.index("palm")
                cx, cy   = hand_centres[palm_idx]
                raw_command = compute_direction(cx, cy, fw, fh)
                draw_crosshair(frame, cx, cy, _GESTURE_COLORS["palm"])
                
        elif n_fists >= 1 and n_palms == 0:
            raw_command = "STOP"
        elif n_palms >= 1:
            # Use the first palm's centre for navigation
            palm_idx = hand_gestures.index("palm")
            cx, cy   = hand_centres[palm_idx]
            raw_command = compute_direction(cx, cy, fw, fh)
            # Draw crosshair at palm centre
            draw_crosshair(frame, cx, cy, _GESTURE_COLORS["palm"])
        else:
            raw_command = "NO_HAND"

        # ── 4. Debounce: require DEBOUNCE_FRAMES of consistent gesture ─────────
        gesture_history.append(raw_command)
        if len(gesture_history) == DEBOUNCE_FRAMES and \
                len(set(gesture_history)) == 1:
            stable_command = raw_command
        elif prev_command:
            stable_command = prev_command   # hold last stable command
        else:
            stable_command = "NO_HAND"

        # ── 5. LAND safety lock ───────────────────────────────────────────────
        if stable_command == "TWO_FISTS":
            land_counter += 1
        else:
            land_counter = 0

        command = stable_command

        if land_counter >= LAND_CONFIRM_FRAMES:
            command = "LAND"

        # ── 6. Print on change & Send to Drone ────────────────────────────────
        if command != prev_command:
            print(f"[NAV] {command}")
            prev_command = command

        # Continuously send RC control to Tello if flying
        if tello is not None and is_flying and command != "LAND":
            lr, fb, ud, yw = 0, 0, 0, 0
            if command == "LEFT": lr = -DRONE_SPEED
            elif command == "RIGHT": lr = DRONE_SPEED
            elif command == "FORWARD": fb = DRONE_SPEED
            elif command == "BACKWARD": fb = -DRONE_SPEED
            elif command == "UP": ud = DRONE_SPEED
            elif command == "DOWN": ud = -DRONE_SPEED
            elif command == "ROTATE_LEFT": yw = -DRONE_SPEED
            elif command == "ROTATE_RIGHT": yw = DRONE_SPEED
            
            # STOP, HOLD, NO_HAND, TWO_FISTS all default to 0,0,0,0
            tello.send_rc_control(lr, fb, ud, yw)

        # ── 7. LAND → quit ────────────────────────────────────────────────────
        if command == "LAND":
            if tello is not None and is_flying:
                print("[NAV] Executing Tello LAND sequence...")
                tello.land()
                is_flying = False
            # Show LAND overlay for half a second before closing
            _draw_hud(frame, command, n_hands, n_fists, land_counter, fw, fh)
            cv2.imshow("Hand Navigator", frame)
            cv2.waitKey(600)
            break

        # ── 8. Draw dead-zone guide + direction arrow ─────────────────────────
        draw_dead_zone(frame)
        if command not in ("STOP", "NO_HAND", "TWO_FISTS"):
            draw_direction_arrow(frame, command)

        # ── 9. HUD overlay ────────────────────────────────────────────────────
        _draw_hud(frame, command, n_hands, n_fists, land_counter, fw, fh)

        cv2.imshow("Hand Navigator", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            if tello is not None and is_flying:
                print("[INFO] Quitting -> landing drone first!")
                tello.land()
            break

    hand_detector.close()
    if tello is not None:
        tello.streamoff()
    else:
        cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


def _draw_hud(frame, command: str, n_hands: int, n_fists: int,
              land_counter: int, fw: int, fh: int):
    """Draw all on-screen HUD elements."""

    # ── Colour palette for the main banner ───────────────────────────────────
    if command == "LAND":
        banner_color = (0, 0, 255)      # red — LAND
        bg_color     = (0, 0, 180)
    elif command == "STOP":
        banner_color = (0, 100, 255)    # orange — STOP
        bg_color     = (0, 50, 180)
    elif command == "NO_HAND":
        banner_color = (120, 120, 120)  # grey
        bg_color     = (30, 30, 30)
    elif command == "TWO_FISTS":
        banner_color = (0, 0, 255)
        bg_color     = (0, 0, 140)
    else:
        banner_color = (50, 220, 255)   # cyan-yellow — navigating
        bg_color     = (20, 60, 20)

    # ── Top banner ────────────────────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (fw, 52), (0, 0, 0), -1)
    cv2.rectangle(frame, (0, 0), (fw, 52), bg_color, -1)
    cv2.putText(
        frame, f"CMD: {command}",
        (12, 38), cv2.FONT_HERSHEY_SIMPLEX, 1.1,
        banner_color, 2, cv2.LINE_AA,
    )

    # ── Hand / gesture info (top-right) ──────────────────────────────────────
    info = f"Hands: {n_hands}  Fists: {n_fists}"
    (iw, ih), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (fw - iw - 20, 8), (fw - 6, ih + 18), (30, 30, 30), -1)
    cv2.putText(
        frame, info,
        (fw - iw - 14, ih + 12),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (200, 200, 200), 1, cv2.LINE_AA,
    )

    # ── LAND confirmation bar ─────────────────────────────────────────────────
    if land_counter > 0:
        progress = min(1.0, land_counter / LAND_CONFIRM_FRAMES)
        bar_w    = int((fw - 20) * progress)
        cv2.rectangle(frame, (10, fh - 26), (fw - 10, fh - 10), (40, 40, 40), -1)
        bar_color = (0, 0, 255) if progress > 0.75 else (0, 140, 255)
        cv2.rectangle(frame, (10, fh - 26), (10 + bar_w, fh - 10), bar_color, -1)
        cv2.putText(
            frame, "LAND LOCK ...",
            (14, fh - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (255, 255, 255), 1, cv2.LINE_AA,
        )
    else:
        # ── Bottom hint ───────────────────────────────────────────────────────
        hint = "Palm=nav | 2nd hand=fwd/bwd/rot | 1 fist=STOP | 2 fists=LAND | Q=quit"
        cv2.putText(
            frame, hint,
            (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
            (160, 160, 160), 1, cv2.LINE_AA,
        )


if __name__ == "__main__":
    main()
