"""
Hand Gesture Detection App  -  OpenCV only
==================================================================
Uses:
  - HSV skin segmentation in a fixed ROI
  - Largest contour + convex hull defects for finger counting

Requirements:
    pip install opencv-python numpy

Usage:
    python hand_gesture_detection_app.py
"""

import cv2
import numpy as np


# -- Config -------------------------------------------------------------------
CAMERA_INDEX = 0
ROI_TOP_LEFT = (320, 80)
ROI_SIZE = (280, 280)  # width, height
MIN_CONTOUR_AREA = 3000
GESTURE_COLOR = (0, 220, 0)
# -----------------------------------------------------------------------------


def preprocess_roi(roi_bgr):
    """Create a clean binary mask for skin-like regions in ROI."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)

    # Broad skin range. You may tune this for your lighting.
    lower_skin = np.array([0, 20, 60], dtype=np.uint8)
    upper_skin = np.array([25, 255, 255], dtype=np.uint8)

    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    mask = cv2.GaussianBlur(mask, (7, 7), 0)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


def count_fingers(contour):
    """
    Estimate extended fingers from convexity defects.
    Returns integer in range [0, 5].
    """
    hull_indices = cv2.convexHull(contour, returnPoints=False)
    if hull_indices is None or len(hull_indices) < 3:
        return 0

    defects = cv2.convexityDefects(contour, hull_indices)
    if defects is None:
        return 0

    finger_gaps = 0
    for i in range(defects.shape[0]):
        s, e, f, d = defects[i, 0]
        start = tuple(contour[s][0])
        end = tuple(contour[e][0])
        far = tuple(contour[f][0])

        a = np.linalg.norm(np.array(end) - np.array(start))
        b = np.linalg.norm(np.array(far) - np.array(start))
        c = np.linalg.norm(np.array(end) - np.array(far))

        if b == 0 or c == 0:
            continue

        angle = np.degrees(np.arccos(np.clip((b * b + c * c - a * a) / (2 * b * c), -1.0, 1.0)))

        # d is depth * 256 in OpenCV
        if angle < 90 and d > 20 * 256:
            finger_gaps += 1

    fingers = min(5, finger_gaps + 1) if finger_gaps > 0 else 0
    return fingers


def classify_gesture(fingers, area_ratio):
    """
    Map low-level measurements to human-friendly gesture labels.
    area_ratio helps distinguish fist vs no hand.
    """
    if area_ratio < 0.03:
        return "No hand"
    if fingers <= 0:
        return "Fist"
    if fingers == 1:
        return "Pointing"
    if fingers == 2:
        return "Peace"
    if fingers == 3:
        return "Three"
    if fingers == 4:
        return "Four"
    return "Open Palm"


def main():
    print("=" * 56)
    print("  Hand Gesture Detection App  (OpenCV only)")
    print("=" * 56)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(
            f"Cannot open camera (index {CAMERA_INDEX}). "
            "Try changing CAMERA_INDEX at the top of the script."
        )

    print("Camera open. Put your hand in ROI. Press  Q  to quit.\n")

    roi_x, roi_y = ROI_TOP_LEFT
    roi_w, roi_h = ROI_SIZE

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        x1 = max(0, min(roi_x, w - 1))
        y1 = max(0, min(roi_y, h - 1))
        x2 = max(1, min(x1 + roi_w, w))
        y2 = max(1, min(y1 + roi_h, h))
        roi = frame[y1:y2, x1:x2]

        mask = preprocess_roi(roi)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        gesture = "No hand"
        fingers = 0

        if contours:
            max_contour = max(contours, key=cv2.contourArea)
            contour_area = cv2.contourArea(max_contour)
            roi_area = float((x2 - x1) * (y2 - y1))
            area_ratio = contour_area / roi_area if roi_area > 0 else 0.0

            if contour_area > MIN_CONTOUR_AREA:
                fingers = count_fingers(max_contour)
                gesture = classify_gesture(fingers, area_ratio)

                cv2.drawContours(roi, [max_contour], -1, (255, 255, 0), 2)
                hull_pts = cv2.convexHull(max_contour)
                cv2.drawContours(roi, [hull_pts], -1, (255, 0, 255), 1)

        cv2.rectangle(frame, (x1, y1), (x2, y2), GESTURE_COLOR, 2)
        cv2.putText(
            frame,
            f"Gesture: {gesture}",
            (10, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            GESTURE_COLOR,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Fingers: {fingers}",
            (10, 68),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "Place hand inside box  |  Q = quit",
            (10, h - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        cv2.imshow("Hand Gesture Detection", frame)
        cv2.imshow("Hand Mask (ROI)", mask)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("Bye!")


if __name__ == "__main__":
    main()
