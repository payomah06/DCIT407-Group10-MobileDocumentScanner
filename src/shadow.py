"""Stage 3: shadow removal. Owner: Shadow + binarization."""
import cv2
import numpy as np


def remove_shadow_opencv(gray, k=31):
    """Baseline: background via dilate + median blur, then I_out = 255 * I / B."""
    bg = cv2.dilate(gray, np.ones((k, k), np.uint8))
    bg = cv2.medianBlur(bg, k)
    out = 255.0 * gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1)
    return np.clip(out, 0, 255).astype(np.uint8)


def remove_shadow_scratch(gray, k=31):
    """TODO: NumPy-only background estimate (max filter + box/median blur), then divide."""
    raise NotImplementedError
