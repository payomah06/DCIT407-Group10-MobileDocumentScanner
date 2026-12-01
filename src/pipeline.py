"""End-to-end pipeline. Week-7 target: OpenCV baseline. Swap in scratch versions later."""
import sys
import cv2
import numpy as np
from .corners import find_corners_opencv
from .shadow import remove_shadow_opencv, remove_shadow_scratch
from .binarize import adaptive_opencv, local_mean_scratch

A4_RATIO = 1.414


def scan(img_bgr, out_w=800, use_scratch=False):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    h, w = gray.shape
    corners = find_corners_opencv(gray)
    if corners is None:   # fallback: whole frame (log as failure case)
        corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    out_h = int(round(out_w * A4_RATIO))
    dst = np.float32([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]])
    if use_scratch:
        from .homography import solve_homography, warp_inverse_bilinear
        H = solve_homography(corners, dst)
        warped = warp_inverse_bilinear(gray, H, out_w, out_h)
    else:
        H = cv2.getPerspectiveTransform(corners, dst)
        warped = cv2.warpPerspective(gray, H, (out_w, out_h))
    if use_scratch:   # scratch stages 2-4 (corner detection is still OpenCV)
        flat = remove_shadow_scratch(warped)
        binary = local_mean_scratch(flat)
    else:
        flat = remove_shadow_opencv(warped)
        binary = adaptive_opencv(flat)
    return {"corners": corners, "warped": warped, "flat": flat, "binary": binary}


if __name__ == "__main__":
    src_path, dst_path = sys.argv[1], sys.argv[2]
    res = scan(cv2.imread(src_path))
    cv2.imwrite(dst_path, res["binary"])
    print("saved", dst_path)
