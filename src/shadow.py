"""Stage 3: shadow removal. Owner: Shadow + binarization."""
import cv2
import numpy as np


def remove_shadow_opencv(gray, k=31):
    """Baseline: background via dilate + median blur, then I_out = 255 * I / B."""
    bg = cv2.dilate(gray, np.ones((k, k), np.uint8))
    bg = cv2.medianBlur(bg, k)
    out = 255.0 * gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def _max_filter(img, k):
    """Square k x k maximum filter (grayscale dilation), NumPy only.
    Separable: max over k horizontal shifts, then k vertical shifts. Edge-replicated."""
    pad = k // 2
    p = np.pad(img, pad, mode="edge")
    h, w = img.shape
    rows = p[:, 0:w]
    for dx in range(1, k):
        rows = np.maximum(rows, p[:, dx:dx + w])
    out = rows[0:h]
    for dy in range(1, k):
        out = np.maximum(out, rows[dy:dy + h])
    return out


def _box_blur(img, k):
    """k x k mean filter via a cumulative-sum (integral image), edge-replicated."""
    pad = k // 2
    h, w = img.shape
    p = np.pad(img.astype(np.float64), pad, mode="edge")
    I = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    I[1:, 1:] = p.cumsum(axis=0).cumsum(axis=1)
    return (I[k:k + h, k:k + w] - I[0:h, k:k + w] - I[k:k + h, 0:w] + I[0:h, 0:w]) / (k * k)


def remove_shadow_scratch(gray, k=31):
    """NumPy-only shadow removal.
    1. Background B: a k x k max filter removes dark text strokes (paper stays bright),
       then a box blur smooths it (the OpenCV baseline uses a median blur here).
    2. Normalise: I_out = 255 * I / B.
    k must be larger than the thickest text stroke."""
    gray = np.asarray(gray)
    bg = _box_blur(_max_filter(gray.astype(np.float64), k), k)
    out = 255.0 * gray.astype(np.float64) / np.maximum(bg, 1.0)
    return np.clip(out, 0, 255).astype(np.uint8)
