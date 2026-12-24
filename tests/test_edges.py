"""Tests for the from-scratch edge detector (D2)."""
import cv2
import numpy as np
import pytest

from src.corners import find_corners_scratch
from src.edges import canny, convolve2d, hysteresis, non_max_suppression, sobel
from src.metrics import quad_iou
from src.synthetic import make_sample


def _image():
    rng = np.random.default_rng(0)
    return rng.integers(0, 256, size=(40, 55), dtype=np.uint8)


def test_convolve2d_matches_cv2_filter2d():
    img = _image()
    kernel = np.array([[0.0, -1.0, 0.0],
                       [-1.0, 4.0, -1.0],
                       [0.0, -1.0, 0.0]])
    # cv2.filter2D is a correlation, so flip the kernel to compare convolution.
    expected = cv2.filter2D(img.astype(np.float64), cv2.CV_64F, kernel[::-1, ::-1],
                            borderType=cv2.BORDER_DEFAULT)
    got = convolve2d(img, kernel)
    assert got.shape == img.shape
    assert got.dtype == np.float64
    assert np.allclose(got, expected, atol=1e-8)


def test_convolve2d_identity_and_constant():
    img = _image().astype(np.float64)
    assert np.allclose(convolve2d(img, np.ones((1, 1))), img)
    flat = np.full((8, 9), 7.0)
    kernel = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(convolve2d(flat, kernel), 70.0)


def test_sobel_matches_cv2_sobel():
    gray = _image()
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag, theta = sobel(gray)

    assert mag.shape == gray.shape
    assert np.allclose(mag, np.hypot(gx, gy), atol=1e-6)
    # Compare angles modulo 2*pi (atan2 has a branch cut at +/-pi).
    diff = np.angle(np.exp(1j * (theta - np.arctan2(gy, gx))))
    assert np.allclose(diff, 0.0, atol=1e-6)


def test_sobel_matches_cv2_on_synthetic_document():
    img, *_ = make_sample(np.random.default_rng(0))
    gray = img[:200, :200]
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag, theta = sobel(gray)
    assert np.allclose(mag, np.hypot(gx, gy), atol=1e-6)
    diff = np.angle(np.exp(1j * (theta - np.arctan2(gy, gx))))
    assert np.allclose(diff, 0.0, atol=1e-6)


@pytest.mark.parametrize("bad", [np.ones((3,)), np.ones((2, 2, 2))])
def test_convolve2d_rejects_non_2d(bad):
    with pytest.raises(ValueError):
        convolve2d(_image(), bad)


def test_non_max_suppression_keeps_only_ridge_crests():
    mag = np.array([[10.0, 50.0, 20.0]], dtype=np.float64)
    # Horizontal gradient: compare left/right neighbours.
    assert np.allclose(non_max_suppression(mag, np.zeros_like(mag)),
                       [[0.0, 50.0, 0.0]])
    # Vertical gradient: top/bottom neighbours -> no crest in a single row.
    assert np.allclose(non_max_suppression(mag, np.full_like(mag, np.pi / 2)),
                       [[0.0, 0.0, 0.0]])


def test_hysteresis_keeps_weak_edges_connected_to_strong():
    nms = np.array([[0.0, 300.0, 100.0, 0.0, 100.0]], dtype=np.float64)
    got = hysteresis(nms, low=50, high=200)
    assert got.dtype == np.uint8
    assert np.array_equal(got, [[0, 255, 255, 0, 0]])


@pytest.mark.parametrize("low,high", [(50, 150), (30, 90)])
def test_canny_matches_cv2_canny(low, high):
    img = cv2.resize(make_sample(np.random.default_rng(0))[0], (320, 240),
                     interpolation=cv2.INTER_AREA)
    ref = cv2.Canny(img, low, high)
    got = canny(img, low, high)
    assert got.shape == img.shape and got.dtype == np.uint8
    assert set(np.unique(got)) <= {0, 255}
    assert (got == ref).mean() > 0.99
    assert abs(np.count_nonzero(got) / max(np.count_nonzero(ref), 1) - 1) < 0.05


def test_canny_powers_find_corners_scratch():
    for i in range(3):
        img, _, _, gt = make_sample(np.random.default_rng(i))
        pred = find_corners_scratch(img)
        assert pred is not None and pred.shape == (4, 2) and pred.dtype == np.float32
        assert quad_iou(pred, gt) > 0.9
