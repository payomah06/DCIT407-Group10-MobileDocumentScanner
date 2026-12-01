"""Stage 4: adaptive binarization. Owner: Shadow + binarization."""
import cv2
import numpy as np


def otsu_opencv(gray):
    return cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]


def adaptive_opencv(gray, block=31, C=10, gaussian=False):
    m = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if gaussian else cv2.ADAPTIVE_THRESH_MEAN_C
    return cv2.adaptiveThreshold(gray, 255, m, cv2.THRESH_BINARY, block, C)


def integral_image(gray):
    """Summed-area table with a zero row/column in front, so the sum over any
    window [y0:y1, x0:x1] is I[y1,x1] - I[y0,x1] - I[y1,x0] + I[y0,x0]."""
    g = np.asarray(gray, dtype=np.float64)
    I = np.zeros((g.shape[0] + 1, g.shape[1] + 1))
    I[1:, 1:] = g.cumsum(axis=0).cumsum(axis=1)
    return I


def _window_sums(I, h, w, block):
    """Sum over a block x block window centred on every pixel of an (h, w) image,
    given the integral image of the edge-padded image (pad = block // 2)."""
    return (I[block:block + h, block:block + w] - I[0:h, block:block + w]
            - I[block:block + h, 0:w] + I[0:h, 0:w])


def _local_stats(gray, block):
    """Local mean and std over block x block windows, via integral images
    (O(1) per pixel regardless of window size). Borders are edge-replicated."""
    if block % 2 == 0:
        raise ValueError("block must be odd")
    h, w = gray.shape
    pad = block // 2
    g = np.pad(np.asarray(gray, dtype=np.float64), pad, mode="edge")
    n = block * block
    mean = _window_sums(integral_image(g), h, w, block) / n
    mean_sq = _window_sums(integral_image(g * g), h, w, block) / n
    std = np.sqrt(np.maximum(mean_sq - mean ** 2, 0.0))
    return mean, std


def local_mean_scratch(gray, block=31, C=10):
    """T(x,y) = mean(window) - C. Pixel is white (255) if above T, else black."""
    mean, _ = _local_stats(gray, block)
    return np.where(gray > mean - C, 255, 0).astype(np.uint8)


def sauvola_scratch(gray, block=31, k=0.2, R=128):
    """Sauvola: T = m * (1 + k * (s / R - 1)), m and s = local mean and std.
    R is the dynamic range of the std (128 for 8-bit images)."""
    mean, std = _local_stats(gray, block)
    T = mean * (1 + k * (std / R - 1))
    return np.where(gray > T, 255, 0).astype(np.uint8)


def otsu_threshold_scratch(gray):
    """Global threshold t maximising between-class variance. Pixels > t are white."""
    hist = np.bincount(np.asarray(gray).ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    levels = np.arange(256)
    w0 = np.cumsum(p)                    # weight of the dark class (<= t)
    mu = np.cumsum(p * levels)           # cumulative mean
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * w0 - mu) ** 2 / (w0 * (1 - w0))
    sigma_b = np.nan_to_num(sigma_b)     # empty classes -> 0
    return int(np.argmax(sigma_b))


def otsu_scratch(gray):
    t = otsu_threshold_scratch(gray)
    return np.where(gray > t, 255, 0).astype(np.uint8)
