"""Evaluation metrics. Owner: Data and evaluation."""
import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def corner_error(pred, gt):
    """Mean pixel distance between ordered corners."""
    return float(np.linalg.norm(np.asarray(pred) - np.asarray(gt), axis=1).mean())


def quad_iou(pred, gt):
    a, b = np.float32(pred), np.float32(gt)
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return float(inter / union) if union > 0 else 0.0


def psnr(a, b):
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a, b):
    return float(structural_similarity(a, b, data_range=255))


def aspect_ratio_error(h, w, target=1.414):
    return abs(h / w - target)


def f_measure(pred_bin, gt_bin):
    """Text (black=0) as positive class."""
    p, g = pred_bin == 0, gt_bin == 0
    tp = (p & g).sum(); prec = tp / max(p.sum(), 1); rec = tp / max(g.sum(), 1)
    return float(2 * prec * rec / max(prec + rec, 1e-9))


def background_std(gray, text_mask=None):
    """Std of background brightness (shadow metric). Pass a mask of non-text pixels if available."""
    v = gray[text_mask] if text_mask is not None else gray
    return float(v.std())
