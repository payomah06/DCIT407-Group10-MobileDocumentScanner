import numpy as np
import pytest

from src.homography import (
    apply_homography,
    aspect_ratio_error,
    estimate_output_size,
    solve_homography,
    warp_inverse_bilinear,
)


def _sample_quad() -> np.ndarray:
    # Ordered: top-left, top-right, bottom-right, bottom-left
    return np.array(
        [
            [10.0, 20.0],
            [110.0, 25.0],
            [115.0, 150.0],
            [15.0, 145.0],
        ],
        dtype=np.float32,
    )


def test_identity_transform():
    quad = _sample_quad()
    H = solve_homography(quad, quad)

    assert H.shape == (3, 3)
    assert np.allclose(H, np.eye(3), atol=1e-5)

    mapped = apply_homography(H, quad)
    assert np.allclose(mapped, quad, atol=1e-4)


def test_known_transform():
    src = np.array(
        [
            [0.0, 0.0],
            [10.0, 0.0],
            [10.0, 10.0],
            [0.0, 10.0],
        ],
        dtype=np.float32,
    )
    dx, dy = 25.0, -5.0
    dst = src + np.array([dx, dy], dtype=np.float32)

    H = solve_homography(src, dst)
    expected_H = np.array(
        [
            [1.0, 0.0, dx],
            [0.0, 1.0, dy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    assert np.allclose(H, expected_H, atol=1e-5)

    pts = np.array([[2.0, 3.0], [8.0, 7.0]], dtype=np.float32)
    mapped = apply_homography(H, pts)
    assert np.allclose(mapped, pts + np.array([dx, dy]), atol=1e-4)


def test_round_trip_points():
    src = _sample_quad()
    dst = np.array(
        [
            [0.0, 0.0],
            [200.0, 0.0],
            [200.0, 280.0],
            [0.0, 280.0],
        ],
        dtype=np.float32,
    )

    H_forward = solve_homography(src, dst)
    H_inverse = solve_homography(dst, src)

    pts = np.array(
        [
            [20.0, 30.0],
            [60.0, 80.0],
            [95.0, 120.0],
        ],
        dtype=np.float32,
    )

    mapped_dst = apply_homography(H_forward, pts)
    round_trip_src = apply_homography(H_inverse, mapped_dst)
    assert np.allclose(round_trip_src, pts, atol=1e-3)

    via_inv = apply_homography(np.linalg.inv(H_forward), mapped_dst)
    assert np.allclose(via_inv, pts, atol=1e-3)


@pytest.mark.parametrize(
    "bad_corners",
    [
        np.array([[0.0, 0.0], [10.0, 10.0], [20.0, 20.0], [30.0, 30.0]], dtype=np.float32),
        np.array([[5.0, 5.0], [5.0, 5.0], [50.0, 5.0], [50.0, 50.0]], dtype=np.float32),
    ],
)
def test_collinear_or_degenerate_corners_raise_error(bad_corners):
    dst = np.array(
        [
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 100.0],
            [0.0, 100.0],
        ],
        dtype=np.float32,
    )
    with pytest.raises((np.linalg.LinAlgError, ValueError)):
        solve_homography(bad_corners, dst)


def test_warp_inverse_bilinear_identity():
    img = np.arange(16 * 16, dtype=np.uint8).reshape(16, 16)
    warped = warp_inverse_bilinear(img, np.eye(3), out_w=16, out_h=16)
    assert warped.shape == img.shape
    assert warped.dtype == np.uint8
    assert np.array_equal(warped, img)


def test_estimate_output_size_a4_ratio():
    quad = np.array(
        [
            [0.0, 0.0],
            [100.0, 0.0],
            [100.0, 141.4],
            [0.0, 141.4],
        ],
        dtype=np.float32,
    )
    out_w, out_h = estimate_output_size(quad)
    assert (out_w, out_h) == (100, 141)
    assert aspect_ratio_error(out_w, out_h, target_ratio=1.414) < 0.01


def test_estimate_output_size_perspective_tilt():
    quad = np.array(
        [
            [20.0, 10.0],
            [180.0, 18.0],
            [195.0, 250.0],
            [10.0, 240.0],
        ],
        dtype=np.float32,
    )
    out_w, out_h = estimate_output_size(quad)
    assert out_w == 185
    assert out_h == 232


def test_estimate_output_size_bad_shape_raises():
    with pytest.raises(ValueError):
        estimate_output_size(np.zeros((3, 2), dtype=np.float32))