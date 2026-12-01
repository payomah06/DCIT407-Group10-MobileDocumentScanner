"""Stage 4: adaptive binarization. Owner: Shadow + binarization."""
import cv2
import numpy as np


def otsu_opencv(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive_opencv(gray, block=31, C=10, gaussian=False):
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if gaussian else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(gray, 255, m, cv2.THRESH_BINARY, block, C)


def integral_image(gray):
    """TODO (scratch): cumulative sums; also need squared version for Sauvola."""
    raise NotImplementedError


def local_mean_scratch(gray, block=31, C=10):
    """TODO: T = mean(window) - C using the integral image."""
    raise NotImplementedError


def sauvola_scratch(gray, block=31, k=0.2, R=128):
    """TODO: T = m * (1 + k * (s / R - 1)) with integral images for m and s."""
    raise NotImplementedError


def otsu_scratch(gray):
    """TODO: maximise between-class variance over 256 levels."""
    raise NotImplementedError
