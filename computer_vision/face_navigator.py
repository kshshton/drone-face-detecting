"""
Face Navigator  –  OpenCV + MediaPipe (Tasks API)
==================================================================
Combines face tracking with hand gesture detection to produce
drone-style navigation commands:

  Face position (horizontal centre):
    • left     – face centre is left of frame centre
    • right    – face centre is right of frame centre

  Face size (bounding-box area vs. reference area):
    • forward  – face area < reference  (face moved further away)
    • backward – face area > reference  (face moved closer)

  Hand gesture (MediaPipe HandLandmarker, Tasks API ≥ 0.10):
    • STOP     – open palm detected anywhere in the frame

Open-palm heuristic:
    All four fingers (index → pinky) are extended, i.e. their tip
    landmark is above (lower y) their MCP landmark.  The thumb is
    counted separately: its tip must be to the side of its IP joint.
    Requires at least 4 out of 5 digits extended.

Requirements:
    pip install opencv-python opencv-contrib-python numpy mediapipe

Usage:
    python face_navigator.py
"""

import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from pathlib import Path


# ── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR    = "face_detection/dataset"   # folder with per-person sub-folders
CAMERA_INDEX   = 0           # 0 = built-in webcam
CONFIDENCE_MAX = 80          # LBPH: lower = more similar
FRAME_SCALE    = 0.5         # downscale factor for face detection

# Navigation thresholds
CENTRE_DEAD_ZONE   = 0.12   # fraction of frame width: |offset| below → "centred"
AREA_DEAD_ZONE_PCT = 0.15   # ±15 % area change → "hold" (no fwd/bwd command)

# Reference face area (pixels²) – set at runtime from the first confident detection
_ref_face_area: float | None = None
REF_FACE_AREA_DEFAULT = 40_000  # fallback if no confident face yet

# MediaPipe: minimum confidence to consider a hand detection valid
MP_DETECTION_CONFIDENCE = 0.75
MP_TRACKING_CONFIDENCE  = 0.60

# Number of fingers that must be extended to call it an open palm (out of 5)
OPEN_PALM_MIN_FINGERS = 4

# MediaPipe HandLandmarker model (auto-downloaded on first run)
MP_MODEL_PATH = Path(__file__).parent / "hand_landmarker.task"
MP_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)
# ─────────────────────────────────────────────────────────────────────────────



# ── Face helpers ──────────────────────────────────────────────────────────────

def load_dataset(dataset_dir: str):
    """
    Read images from dataset/<name>/ sub-folders.
    Returns (recognizer, label_map, face_cascade).
    """
    dataset_path = Path(dataset_dir)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset folder '{dataset_dir}' not found.")

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    faces, labels, label_map = [], [], {}

    person_dirs = sorted([p for p in dataset_path.iterdir() if p.is_dir()])
    if not person_dirs:
        raise ValueError(f"No sub-folders found inside '{dataset_dir}'.")

    for label_id, person_dir in enumerate(person_dirs):
        name = person_dir.name
        label_map[label_id] = name
        images = [f for f in person_dir.iterdir()
                  if f.suffix.lower() in image_extensions]

        loaded = 0
        for img_path in images:
            img = cv2.imread(str(img_path))
            if img is None:
                print(f"  [WARN] Could not read {img_path.name}, skipping.")
                continue

            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            detected = face_cascade.detectMultiScale(
                gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
            )

            if len(detected) == 0:
                print(f"  [WARN] No face in {img_path.name}, skipping.")
                continue

            x, y, w, h = max(detected, key=lambda r: r[2] * r[3])
            face_roi = cv2.resize(gray[y:y+h, x:x+w], (200, 200))
            faces.append(face_roi)
            labels.append(label_id)
            loaded += 1

        print(f"  '{name}': {loaded}/{len(images)} images loaded")

    if not faces:
        raise ValueError("No faces found in the dataset. Check your images.")

    print(f"\nTraining on {len(faces)} face(s) for {len(label_map)} person(s)...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    print("Training complete.\n")

    return recognizer, label_map, face_cascade


# ── MediaPipe hand-gesture helpers (Tasks API ≥ 0.10) ────────────────────────

# Landmark indices (same numbering as classic API)
_FINGERTIP_IDS  = [4, 8, 12, 16, 20]  # thumb, index, middle, ring, pinky tips
_FINGER_MCP_IDS = [2, 5,  9, 13, 17]  # corresponding MCP / IP base joints

# Skeleton connections for manual drawing (pairs of landmark indices)
_HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),           # thumb
    (0,5),(5,6),(6,7),(7,8),           # index
    (0,9),(9,10),(10,11),(11,12),      # middle
    (0,13),(13,14),(14,15),(15,16),    # ring
    (0,17),(17,18),(18,19),(19,20),    # pinky
    (5,9),(9,13),(13,17),              # palm knuckles
]


def ensure_model() -> str:
    """Download hand_landmarker.task if not present. Returns path as str."""
    if not MP_MODEL_PATH.exists():
        print(f"[INFO] Downloading MediaPipe hand model → {MP_MODEL_PATH}")
        urllib.request.urlretrieve(MP_MODEL_URL, MP_MODEL_PATH)
        print("[INFO] Download complete.")
    return str(MP_MODEL_PATH)


def build_hand_detector() -> mp_vision.HandLandmarker:
    """Create a HandLandmarker in VIDEO mode (processes frame-by-frame)."""
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=ensure_model()),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=MP_DETECTION_CONFIDENCE,
        min_hand_presence_confidence=MP_TRACKING_CONFIDENCE,
        min_tracking_confidence=MP_TRACKING_CONFIDENCE,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def is_open_palm(landmarks: list, min_fingers: int = OPEN_PALM_MIN_FINGERS) -> bool:
    """
    Return True when the hand looks like an open palm.

    landmarks: list of NormalizedLandmark (Tasks API format, index 0–20).
    Strategy (works for both hands):
      - Fingers 1-4 (index → pinky): extended when tip.y < mcp.y
      - Thumb: tip farther from wrist than the IP joint (x-axis check)
    Requires at least `min_fingers` out of 5 to be extended.
    """
    extended = 0

    # Thumb: tip(4) vs IP(3) distance from wrist(0)
    wrist_x = landmarks[0].x
    if abs(landmarks[4].x - wrist_x) > abs(landmarks[3].x - wrist_x):
        extended += 1

    # Fingers 1–4
    for tip_id, mcp_id in zip(_FINGERTIP_IDS[1:], _FINGER_MCP_IDS[1:]):
        if landmarks[tip_id].y < landmarks[mcp_id].y:
            extended += 1

    return extended >= min_fingers


def draw_hand_landmarks(frame, landmarks: list, is_palm: bool):
    """Draw hand skeleton manually (Tasks API has no built-in draw helper)."""
    fh, fw = frame.shape[:2]
    bone_color = (0, 0, 255) if is_palm else (0, 200, 255)

    # Convert normalised coords → pixel coords
    pts = [(int(lm.x * fw), int(lm.y * fh)) for lm in landmarks]

    # Draw bones
    for a, b in _HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], bone_color, 2, cv2.LINE_AA)

    # Draw joints
    for pt in pts:
        cv2.circle(frame, pt, 4, (255, 255, 255), -1)


# ── Navigation logic ──────────────────────────────────────────────────────────

def compute_navigation(face_cx: int, face_area: float, frame_w: int) -> dict:
    """
    Given the face centre-x, its bounding-box area, and the frame width,
    return a dict with keys:
        horizontal : 'left' | 'right' | 'centred'
        depth      : 'forward' | 'backward' | 'hold'
    """
    global _ref_face_area

    # ── set reference area from first sizable detection ──────────────────────
    if _ref_face_area is None:
        _ref_face_area = face_area if face_area > 4_000 else REF_FACE_AREA_DEFAULT

    # ── horizontal ────────────────────────────────────────────────────────────
    offset_ratio = (face_cx - frame_w / 2) / frame_w   # negative = left
    if offset_ratio < -CENTRE_DEAD_ZONE:
        horizontal = "left"
    elif offset_ratio > CENTRE_DEAD_ZONE:
        horizontal = "right"
    else:
        horizontal = "centred"

    # ── depth ─────────────────────────────────────────────────────────────────
    ratio = face_area / _ref_face_area
    if ratio < (1.0 - AREA_DEAD_ZONE_PCT):
        depth = "forward"
    elif ratio > (1.0 + AREA_DEAD_ZONE_PCT):
        depth = "backward"
    else:
        depth = "hold"

    return {"horizontal": horizontal, "depth": depth}


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 58)
    print("  Face Navigator  (face tracking + stop gesture)")
    print("=" * 58)
    print(f"\nLoading dataset from '{DATASET_DIR}/' ...\n")

    recognizer, label_map, face_cascade = load_dataset(DATASET_DIR)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera (index {CAMERA_INDEX}). "
            "Try changing CAMERA_INDEX at the top of the script."
        )

    # ── MediaPipe HandLandmarker setup ────────────────────────────────────────
    hand_detector = build_hand_detector()

    frame_timestamp_ms = 0

    prev_command = ""

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)   # mirror so left/right feel natural
        fh, fw = frame.shape[:2]

        # ── 1. Hand gesture via MediaPipe Tasks API (open palm = STOP) ────────
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        frame_timestamp_ms += 33   # ~30 fps; must be monotonically increasing
        hand_result = hand_detector.detect_for_video(mp_image, frame_timestamp_ms)

        stop_detected = False
        if hand_result.hand_landmarks:
            landmarks = hand_result.hand_landmarks[0]   # list[NormalizedLandmark]
            stop_detected = is_open_palm(landmarks)
            draw_hand_landmarks(frame, landmarks, stop_detected)

        # ── 2. Face detection & recognition ──────────────────────────────────
        small      = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        detected   = face_cascade.detectMultiScale(
            gray_small, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        nav_cmd    = None
        face_found = False
        sx = int(1 / FRAME_SCALE)

        for (x, y, w, h) in detected:
            x1, y1, x2, y2 = x*sx, y*sx, (x+w)*sx, (y+h)*sx

            face_roi = cv2.resize(
                cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY),
                (200, 200)
            )
            label_id, confidence = recognizer.predict(face_roi)

            if confidence < CONFIDENCE_MAX:
                name  = label_map.get(label_id, "Unknown")
                pct   = max(0, int(100 - confidence))
                color = (0, 220, 0)
            else:
                name  = "Unknown"
                pct   = 0
                color = (0, 0, 220)

            # ── Navigation for the first detected face ────────────────────
            if not face_found:
                face_cx   = (x1 + x2) // 2
                face_area = float((x2 - x1) * (y2 - y1))
                nav_cmd   = compute_navigation(face_cx, face_area, fw)
                face_found = True

            # ── Draw face box + label ─────────────────────────────────────
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label_text = f"{name}  {pct}%"
            (tw, th), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1
            )
            cv2.rectangle(frame, (x1, y2 - th - 10), (x1 + tw + 6, y2), color, -1)
            cv2.putText(
                frame, label_text, (x1 + 3, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

            # Centre crosshair on face
            cv2.circle(frame, (face_cx, (y1 + y2) // 2), 5, color, -1)

        # ── 3. Compose final command ──────────────────────────────────────────
        if stop_detected:
            command = "STOP"
        elif nav_cmd is not None:
            h_cmd = nav_cmd["horizontal"]
            d_cmd = nav_cmd["depth"]
            command = f"{h_cmd.upper()} | {d_cmd.upper()}"
        else:
            command = "NO FACE DETECTED"

        # Print only when command changes (reduce console noise)
        if command != prev_command:
            print(f"[NAV] {command}")
            prev_command = command

        # ── 4. Overlay HUD ───────────────────────────────────────────────────
        # Gesture status badge (top-right corner)
        badge_color = (0, 0, 255) if stop_detected else (80, 80, 80)
        badge_label = "PALM: STOP" if stop_detected else "PALM: ---"
        (bw, bh), _ = cv2.getTextSize(badge_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        bx = fw - bw - 20
        cv2.rectangle(frame, (bx - 6, 8), (fw - 8, bh + 16), badge_color, -1)
        cv2.putText(
            frame, badge_label, (bx, bh + 10),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6,
            (255, 255, 255), 1, cv2.LINE_AA,
        )

        # Main command banner
        banner_color = (0, 0, 255) if stop_detected else (50, 220, 255)
        cv2.rectangle(frame, (0, 0), (fw, 50), (0, 0, 0), -1)
        cv2.putText(
            frame, f"CMD: {command}",
            (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 1.0,
            banner_color, 2, cv2.LINE_AA,
        )

        # Bottom hint
        cv2.putText(
            frame, "Open Palm anywhere = STOP  |  Q = quit",
            (10, fh - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
            (180, 180, 180), 1, cv2.LINE_AA,
        )

        cv2.imshow("Face Navigator", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    hand_detector.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
