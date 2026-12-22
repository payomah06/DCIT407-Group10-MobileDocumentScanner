"""End-to-end pipeline. Week-7 target: OpenCV baseline. Swap in scratch versions later."""
import sys
import cv2
import numpy as np
from . import corners as corners_module
from .corners import find_corners_opencv, order_corners
from .shadow import remove_shadow_opencv, remove_shadow_scratch
from .binarize import adaptive_opencv, local_mean_scratch

A4_RATIO = 1.414

# corner_method -> function name in src/corners.py (owned by the Detection team).
# The scratch and Hough functions are looked up when scan() runs, so they are
# picked up automatically once Detection adds them; until then scan() falls back.
CORNER_METHODS = {
    "opencv": "find_corners_opencv",
    "scratch": "find_corners_scratch",
    "hough": "find_corners_hough",
}


def _checked_corners(found, gray_shape):
    """Return found as ordered (4, 2) float32 corners, or None if they are unusable."""
    try:
        pts = np.asarray(found, dtype=np.float32).reshape(4, 2)
    except (TypeError, ValueError):
        return None
    if not np.all(np.isfinite(pts)):
        return None
    pts = order_corners(pts)
    x, y = pts[:, 0], pts[:, 1]
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if area < 0.01 * gray_shape[0] * gray_shape[1]:   # degenerate or tiny quadrilateral
        return None
    return pts


def detect_corners(gray, method="opencv"):
    """Find the page corners with the chosen method, falling back safely.

    Order of attempts: the requested method, then OpenCV contours, then the whole
    frame. Never raises because a scratch or Hough detector is missing or broken.
    Returns (corners, info): corners is an ordered (4, 2) float32 array (TL, TR,
    BR, BL); info says which method actually ran, so fallbacks are not mistaken
    for successes of the requested method.
    """
    if method not in CORNER_METHODS:
        raise ValueError(f"corner_method must be one of {sorted(CORNER_METHODS)}, got {method!r}")
    h, w = gray.shape
    error = None
    if method != "opencv":
        name = CORNER_METHODS[method]
        detector = getattr(corners_module, name, None)
        if detector is None:
            error = f"{name} does not exist in src/corners.py yet"
        else:
            try:
                found = detector(gray)
            except NotImplementedError:
                error = f"{name} is not implemented yet"
            except Exception as exc:   # a bug in a detector must not crash the demo
                error = f"{name} raised {type(exc).__name__}: {exc}"
            else:
                corners = None if found is None else _checked_corners(found, gray.shape)
                if corners is not None:
                    info = {"corner_method_requested": method, "corner_method_used": method,
                            "corner_fallback": False, "corner_error": None}
                    return corners, info
                error = (f"{name} found no page" if found is None
                         else f"{name} returned unusable corners")

    used = "opencv"
    corners = find_corners_opencv(gray)
    if corners is None:
        corners = corners_module.find_page_fallback(gray)
        if corners is not None:
            used = "brightness"
            error = (error + "; " if error else "") + "OpenCV found no page, segmented it by brightness"
    if corners is None:   # last resort: whole frame (log as failure case)
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        used = "full_frame"
        error = (error + "; " if error else "") + "OpenCV found no page, using the whole frame"
    info = {"corner_method_requested": method, "corner_method_used": used,
            "corner_fallback": used != method, "corner_error": error}
    return corners, info


def scan(img_bgr, out_w=800, use_scratch=False, corner_method="opencv"):
    """Run the full pipeline. corner_method: "opencv" (default), "scratch" or "hough"."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    corners, corner_info = detect_corners(gray, corner_method)
    out_h = int(round(out_w * A4_RATIO))
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    if use_scratch:
        from .homography import solve_homography, warp_inverse_bilinear
        H = solve_homography(corners, dst)
        warped = warp_inverse_bilinear(gray, H, out_w, out_h)
    else:
        H = cv2.getPerspectiveTransform(corners, dst)
        warped = cv2.warpPerspective(gray, H, (out_w, out_h))
    if use_scratch:   # scratch stages 2-4 (corner detection is chosen by corner_method)
        flat = remove_shadow_scratch(warped)
        binary = local_mean_scratch(flat)
    else:
        flat = remove_shadow_opencv(warped)
        binary = adaptive_opencv(flat)
    return {"corners": corners, "warped": warped, "flat": flat, "binary": binary,
            **corner_info}


if __name__ == "__main__":
    src_path, dst_path = sys.argv[1], sys.argv[2]
    res = scan(cv2.imread(src_path))
    cv2.imwrite(dst_path, res["binary"])
    print("saved", dst_path)
