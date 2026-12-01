"""Stage 1b: find the 4 page corners and order them TL, TR, BR, BL."""
import cv2
import numpy as np


def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL (sum / diff trick)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()   # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_corners_opencv(gray):
    """Baseline: Canny -> contours -> approxPolyDP. Returns ordered (4,2) or None."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.1 * gray.size:
            return order_corners(approx)
    return None   # caller decides fallback (log this: it's a failure case)


def find_corners_hough(gray):
    """TODO (Detection): second method for the comparison (Hough lines or Harris)."""
    raise NotImplementedError
