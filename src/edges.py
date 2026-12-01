"""Stage 1a: edge detection FROM SCRATCH (NumPy only). Owner: Detection."""
import numpy as np


def convolve2d(img, kernel):
    """TODO: same-size convolution without cv2."""
    raise NotImplementedError


def sobel(gray):
    """TODO: return (magnitude, theta) with G = sqrt(Gx^2+Gy^2), theta = atan2(Gy, Gx)."""
    raise NotImplementedError


def non_max_suppression(mag, theta):
    raise NotImplementedError


def hysteresis(nms, low, high):
    raise NotImplementedError


def canny(gray, low=50, high=150):
    raise NotImplementedError
