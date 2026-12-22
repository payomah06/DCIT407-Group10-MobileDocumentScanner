"""Tests for pipeline.scan and its corner-detector fallback (Demo and integration).

The Detection team's detectors are replaced with stand-ins here (monkeypatch), so
these tests keep passing whether or not find_corners_scratch / find_corners_hough
exist yet or work yet.
"""
import numpy as np
import pytest

from src import corners as corners_module
from src.pipeline import scan
from src.synthetic import make_sample

RESULT_KEYS = {"corners", "warped", "flat", "binary", "corner_method_requested",
               "corner_method_used", "corner_fallback", "corner_error"}


@pytest.fixture(scope="module")
def sample():
    img, _page, _gt_bin, gt_corners = make_sample(np.random.default_rng(0))
    return img, gt_corners


def test_default_uses_opencv_without_fallback(sample):
    img, gt_corners = sample
    res = scan(img)
    assert RESULT_KEYS <= set(res)
    assert res["corner_method_used"] == "opencv"
    assert res["corner_fallback"] is False
    assert res["corner_error"] is None
    assert res["corners"].shape == (4, 2) and res["corners"].dtype == np.float32
    assert np.abs(res["corners"] - gt_corners).max() < 15   # found the real page
    assert res["binary"].dtype == np.uint8 and res["binary"].ndim == 2


def test_default_same_as_explicit_opencv(sample):
    img, _ = sample
    a, b = scan(img), scan(img, corner_method="opencv")
    for key in ("corners", "warped", "flat", "binary"):
        assert np.array_equal(a[key], b[key])


@pytest.mark.parametrize("use_scratch", [False, True])
def test_working_detector_is_used(sample, monkeypatch, use_scratch):
    img, gt_corners = sample
    # Return the true corners in a scrambled order: scan must re-order them TL, TR, BR, BL.
    monkeypatch.setattr(corners_module, "find_corners_hough",
                        lambda gray: gt_corners[[2, 0, 3, 1]], raising=False)
    res = scan(img, use_scratch=use_scratch, corner_method="hough")
    assert res["corner_method_used"] == "hough"
    assert res["corner_fallback"] is False
    assert np.allclose(res["corners"], gt_corners)


def _raise_not_implemented(gray):
    raise NotImplementedError


def _raise_bug(gray):
    raise RuntimeError("bug in detector")


@pytest.mark.parametrize("method", ["scratch", "hough"])
@pytest.mark.parametrize("detector, message", [
    (None, "does not exist"),                                   # function not written yet
    (_raise_not_implemented, "not implemented"),                # placeholder still in place
    (_raise_bug, "RuntimeError"),                               # detector crashes
    (lambda gray: None, "found no page"),                       # detector gives up
    (lambda gray: np.zeros((4, 2)), "unusable corners"),        # degenerate quadrilateral
    (lambda gray: np.array([1, 2, 3]), "unusable corners"),     # wrong shape
    (lambda gray: np.full((4, 2), np.nan), "unusable corners"),  # not finite
])
def test_broken_detector_falls_back_to_opencv(sample, monkeypatch, method, detector, message):
    img, _ = sample
    name = "find_corners_scratch" if method == "scratch" else "find_corners_hough"
    if detector is None:
        monkeypatch.delattr(corners_module, name, raising=False)
    else:
        monkeypatch.setattr(corners_module, name, detector, raising=False)
    res = scan(img, corner_method=method)
    assert res["corner_method_requested"] == method
    assert res["corner_method_used"] == "opencv"
    assert res["corner_fallback"] is True
    assert message in res["corner_error"]
    assert np.array_equal(res["binary"], scan(img)["binary"])   # same output as plain OpenCV


def test_no_page_anywhere_uses_whole_frame():
    blank = np.full((300, 400), 128, np.uint8)   # nothing to detect
    res = scan(blank)
    assert res["corner_method_used"] == "full_frame"
    assert res["corner_fallback"] is True
    assert np.array_equal(res["corners"], np.float32([[0, 0], [399, 0], [399, 299], [0, 299]]))
    assert res["binary"].dtype == np.uint8


def test_unknown_method_is_rejected(sample):
    img, _ = sample
    with pytest.raises(ValueError, match="corner_method"):
        scan(img, corner_method="harris")
