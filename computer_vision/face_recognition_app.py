"""
Face Recognition App  –  OpenCV only
==================================================================
Uses:
  • Haar Cascade  – fast face detection
  • LBPH          – face recognition

Requirements:
    pip install opencv-python numpy

Usage:
    python face_recognition_app.py
"""

import os
import cv2
import numpy as np
from pathlib import Path


# ── Config ───────────────────────────────────────────────────────────────────
DATASET_DIR    = "face_detection/dataset"       # folder containing per-person sub-folders
CAMERA_INDEX   = 0               # 0 = built-in webcam
CONFIDENCE_MAX = 80              # LBPH: lower = more similar (< 80 is a good match)
FRAME_SCALE    = 0.5             # downscale before detection for speed
UNKNOWN_LABEL  = "Unknown"
# ─────────────────────────────────────────────────────────────────────────────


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

            # Use the largest detected face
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


def main():
    print("=" * 50)
    print("  Face Recognition App  (OpenCV only)")
    print("=" * 50)
    print(f"\nLoading dataset from '{DATASET_DIR}/' ...\n")

    recognizer, label_map, face_cascade = load_dataset(DATASET_DIR)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera (index {CAMERA_INDEX}). "
            "Try changing CAMERA_INDEX at the top of the script."
        )

    print("Camera open. Press  Q  to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # Downscale for faster detection
        small = cv2.resize(frame, (0, 0), fx=FRAME_SCALE, fy=FRAME_SCALE)
        gray_small = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        detected = face_cascade.detectMultiScale(
            gray_small, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        for (x, y, w, h) in detected:
            # Scale coords back to original frame size
            sx = int(1 / FRAME_SCALE)
            x1, y1, x2, y2 = x*sx, y*sx, (x+w)*sx, (y+h)*sx

            face_roi = cv2.resize(
                cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY),
                (200, 200)
            )

            label_id, confidence = recognizer.predict(face_roi)

            if confidence < CONFIDENCE_MAX:
                name = label_map.get(label_id, UNKNOWN_LABEL)
                # Convert LBPH distance to a friendlier 0–100% score
                display_pct = max(0, int(100 - confidence))
                label_text = f"{name}  {display_pct}%"
                color = (0, 220, 0)   # green
            else:
                label_text = UNKNOWN_LABEL
                color = (0, 0, 220)   # red

            # Draw bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Draw label background + text
            (tw, th), _ = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1
            )
            cv2.rectangle(
                frame, (x1, y2 - th - 10), (x1 + tw + 6, y2), color, -1
            )
            cv2.putText(
                frame, label_text, (x1 + 3, y2 - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 1, cv2.LINE_AA,
            )

        # HUD
        cv2.putText(
            frame, "Face Recognition  |  Q = quit",
            (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
            (200, 200, 200), 1, cv2.LINE_AA,
        )

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()