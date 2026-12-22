"""Tests for the Detection team's second method and fallback."""
import numpy as np

from src.corners import find_corners_hough, find_page_fallback
from src.metrics import quad_iou
from src.synthetic import make_sample


def test_hough_finds_synthetic_pages():
    rng = np.random.default_rng(0)
    ious = []
    for _ in range(10):
        img, _, _, gt = make_sample(rng)
        pred = find_corners_hough(img)
        assert pred is None or (pred.shape == (4, 2) and pred.dtype == np.float32)
        ious.append(0.0 if pred is None else quad_iou(pred, gt))
    assert sum(i >= 0.9 for i in ious) >= 9


def test_blank_image_returns_none():
    blank = np.full((300, 400), 128, np.uint8)
    assert find_corners_hough(blank) is None
    assert find_page_fallback(blank) is None


def test_fallback_finds_bright_page():
    img, _, _, gt = make_sample(np.random.default_rng(0))
    assert quad_iou(find_page_fallback(img), gt) > 0.9
