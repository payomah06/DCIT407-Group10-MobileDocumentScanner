"""Stage 2: homography + warp FROM SCRATCH (NumPy only). Owner: Geometry.
Must-have piece: do NOT rely on cv2.getPerspectiveTransform / warpPerspective here."""
import numpy as np


def solve_homography(src, dst):
    """src, dst: (4,2). Build the 8x8 system (h33 = 1) and use np.linalg.solve.
    x' = (h11 x + h12 y + h13) / (h31 x + h32 y + 1), same for y'. Return 3x3 H."""
    raise NotImplementedError


def warp_inverse_bilinear(img, H, out_w, out_h):
    """Loop (or vectorise) over OUTPUT pixels, map back with inv(H), bilinear interpolate."""
    raise NotImplementedError
