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
    raise NotImplementedError


def hysteresis(nms, low, high):
    raise NotImplementedError


def canny(gray, low=50, high=150):
    raise NotImplementedError
