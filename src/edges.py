"""Stage 1a: edge detection FROM SCRATCH (NumPy only). Owner: Detection."""
import numpy as np


# OpenCV's 3x3 Sobel kernels (correlation form: Gx = [-1 0 1; -2 0 2; -1 0 1],
# Gy = [-1 -2 -1; 0 0 0; 1 2 1]), rotated 180 degrees for convolve2d's flip.
_SOBEL_X = np.array([[1.0, 0.0, -1.0],
                     [2.0, 0.0, -2.0],
                     [1.0, 0.0, -1.0]])
_SOBEL_Y = np.array([[1.0, 2.0, 1.0],
                     [0.0, 0.0, 0.0],
                     [-1.0, -2.0, -1.0]])


def convolve2d(img, kernel):
    """Same-size 2-D convolution, NumPy only (no cv2).

    The kernel is flipped before sliding, as in mathematical convolution.
    Boundaries are reflect101-padded, matching cv2's default border mode
    (BORDER_DEFAULT), so the result has the same shape as img and is float64.
    """
    img = np.asarray(img, dtype=np.float64)
    kernel = np.asarray(kernel, dtype=np.float64)
    if img.ndim != 2 or kernel.ndim != 2:
        raise ValueError("img and kernel must both be 2-D")
    kh, kw = kernel.shape
    if kh == 0 or kw == 0:
        raise ValueError("kernel must not be empty")

    h, w = img.shape
    top, bottom = kh // 2, kh - 1 - kh // 2
    left, right = kw // 2, kw - 1 - kw // 2
    padded = np.pad(img, ((top, bottom), (left, right)), mode="reflect")

    flipped = kernel[::-1, ::-1]
    out = np.zeros((h, w), dtype=np.float64)
    for j in range(kh):
        for i in range(kw):
            out += flipped[j, i] * padded[j:j + h, i:i + w]
    return out


def sobel(gray):
    """Return (magnitude, theta) with G = sqrt(Gx^2+Gy^2), theta = atan2(Gy, Gx).

    Gx and Gy match cv2.Sobel(gray, cv2.CV_64F, dx, dy, ksize=3) with OpenCV's
    default border handling; theta is in radians, in [-pi, pi].
    """
    gray = np.asarray(gray)
    gx = convolve2d(gray, _SOBEL_X)
    gy = convolve2d(gray, _SOBEL_Y)
    return np.hypot(gx, gy), np.arctan2(gy, gx)


def non_max_suppression(mag, theta):
    """Thin ridges by keeping only local maxima along the gradient direction.

    theta is the gradient angle in radians (atan2(Gy, Gx)), quantised into the
    four 45-degree sectors (0, 45, 90, 135 degrees). A pixel survives if its
    magnitude is strictly greater than the neighbour behind it and at least as
    large as the one ahead, matching cv2.Canny's non-maximum suppression.
    Returns a float64 array of surviving magnitudes (0 elsewhere).
    """
    mag = np.asarray(mag, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    sec = (np.floor(((theta + np.pi / 8) % np.pi) / (np.pi / 4)).astype(np.intp)) % 4
    p = np.pad(mag, 1, mode="reflect")
    c = p[1:-1, 1:-1]
    left = np.choose(sec, [p[1:-1, :-2], p[:-2, :-2], p[:-2, 1:-1], p[:-2, 2:]])
    right = np.choose(sec, [p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2]])
    return np.where((c > left) & (c >= right), c, 0.0)


def _dilate3(mask):
    """Binary 3x3 dilation (8-neighbourhood), zero-padded."""
    p = np.pad(mask, 1)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def hysteresis(nms, low, high):
    """Keep strong edges (> high) and weak edges (> low) connected to them.

    Iteratively grows the kept set by 8-neighbours until no more weak pixels
    join, which is equivalent to cv2.Canny's hysteresis tracking.
    Returns a uint8 edge map (255 = edge, 0 = background).
    """
    nms = np.asarray(nms)
    keep = nms > high
    weak = nms > low
    while True:
        grown = weak & _dilate3(keep) & ~keep
        if not grown.any():
            break
        keep |= grown
    return (keep * 255).astype(np.uint8)


def canny(gray, low=50, high=150):
    """Canny edge detector, NumPy only (no cv2).

    Sobel gradients -> L1 magnitude |Gx| + |Gy| (cv2.Canny's default) ->
    non-maximum suppression -> hysteresis. Like cv2.Canny, no Gaussian blur is
    applied here; blur the input first if desired (find_corners_scratch does).
    Returns a same-shape uint8 edge map (255 = edge, 0 = background), matching
    the contract expected by src/corners.find_corners_scratch().
    """
    gray = np.asarray(gray)
    gx = convolve2d(gray, _SOBEL_X)
    gy = convolve2d(gray, _SOBEL_Y)
    mag = np.abs(gx) + np.abs(gy)
    theta = np.arctan2(gy, gx)
    return hysteresis(non_max_suppression(mag, theta), low, high)
