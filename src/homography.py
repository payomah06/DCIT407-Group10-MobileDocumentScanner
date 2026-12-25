"""Stage 2: homography + warp FROM SCRATCH (NumPy only). Owner: Geometry.
Must-have piece: this module must not call cv2.getPerspectiveTransform / warpPerspective."""
import numpy as np


def solve_homography(src, dst):
    """Solve the 3x3 homography H (h33 = 1) mapping src -> dst from 4 point pairs.

    x' = (h11 x + h12 y + h13) / (h31 x + h32 y + 1)
    y' = (h21 x + h22 y + h23) / (h31 x + h32 y + 1)
    Multiplying out gives 2 linear equations per pair -> 8 equations, 8 unknowns.
    """
    src = np.asarray(src, dtype=np.float64).reshape(4, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(4, 2)
    A = np.zeros((8, 8))
    b = np.zeros(8)
    for i, ((x, y), (u, v)) in enumerate(zip(src, dst)):
        A[2 * i]     = [x, y, 1, 0, 0, 0, -x * u, -y * u]
        A[2 * i + 1] = [0, 0, 0, x, y, 1, -x * v, -y * v]
        b[2 * i], b[2 * i + 1] = u, v
    h = np.linalg.solve(A, b)          # raises LinAlgError if 3 points are collinear
    return np.append(h, 1.0).reshape(3, 3)


def apply_homography(H, pts):
    """Map (N,2) points through H (with the perspective divide)."""
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    return p[:, :2] / p[:, 2:3]


def warp_inverse_bilinear(img, H, out_w, out_h, fill=0):
    """Inverse warp: for every OUTPUT pixel, map back through inv(H) into the source
    image and sample it bilinearly. H maps source -> output coordinates.
    Vectorised over all output pixels (no Python pixel loop). Works for gray or colour."""
    img = np.asarray(img)
    h_in, w_in = img.shape[:2]
    Hinv = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(out_w), np.arange(out_h))
    ones = np.ones_like(xs)
    pts = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).astype(np.float64) @ Hinv.T
    sx = (pts[:, 0] / pts[:, 2]).reshape(out_h, out_w)
    sy = (pts[:, 1] / pts[:, 2]).reshape(out_h, out_w)

    x0 = np.floor(sx).astype(np.int64); y0 = np.floor(sy).astype(np.int64)
    x1, y1 = x0 + 1, y0 + 1
    wx = sx - x0; wy = sy - y0
    inside = (sx >= 0) & (sx <= w_in - 1) & (sy >= 0) & (sy <= h_in - 1)

    x0c = np.clip(x0, 0, w_in - 1); x1c = np.clip(x1, 0, w_in - 1)
    y0c = np.clip(y0, 0, h_in - 1); y1c = np.clip(y1, 0, h_in - 1)
    if img.ndim == 3:
        wx = wx[..., None]; wy = wy[..., None]; inside = inside[..., None]
    f = img.astype(np.float64)
    top = f[y0c, x0c] * (1 - wx) + f[y0c, x1c] * wx
    bot = f[y1c, x0c] * (1 - wx) + f[y1c, x1c] * wx
    out = top * (1 - wy) + bot * wy
    out = np.where(inside, out, fill)
    if np.issubdtype(img.dtype, np.integer):
        out = np.clip(np.rint(out), 0, np.iinfo(img.dtype).max)
    return out.astype(img.dtype)


def estimate_output_size(corners):
    """Estimate (out_w, out_h) from (4, 2) corners ordered TL, TR, BR, BL."""
    pts = np.asarray(corners, dtype=np.float64)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected corners of shape (4, 2), got {pts.shape}")

    tl, tr, br, bl = pts
    width_top = np.linalg.norm(tr - tl)
    width_bottom = np.linalg.norm(br - bl)
    height_left = np.linalg.norm(bl - tl)
    height_right = np.linalg.norm(br - tr)

    out_w = max(1, int(round(max(width_top, width_bottom))))
    out_h = max(1, int(round(max(height_left, height_right))))
    return out_w, out_h


def aspect_ratio_error(out_w, out_h, target_ratio=1.414):
    """Return relative error of max(w, h) / min(w, h) against target_ratio."""
    short_side = max(1, min(out_w, out_h))
    long_side = max(out_w, out_h)
    ratio = long_side / short_side
    return abs(ratio - target_ratio) / target_ratio





def warp_inverse_nearest(img, H, out_w, out_h, fill=0):
    """Inverse warp with nearest-neighbour sampling.

    Same inverse mapping as warp_inverse_bilinear, but each output pixel takes
    the single closest source pixel instead of blending four neighbours.
    H maps source -> output coordinates. Vectorised; works for gray or colour.
    """
    img = np.asarray(img)
    h_in, w_in = img.shape[:2]
    Hinv = np.linalg.inv(H)
    xs, ys = np.meshgrid(np.arange(out_w), np.arange(out_h))
    ones = np.ones_like(xs)
    pts = np.stack([xs, ys, ones], axis=-1).reshape(-1, 3).astype(np.float64) @ Hinv.T
    sx = (pts[:, 0] / pts[:, 2]).reshape(out_h, out_w)
    sy = (pts[:, 1] / pts[:, 2]).reshape(out_h, out_w)

    xi = np.rint(sx).astype(np.int64)
    yi = np.rint(sy).astype(np.int64)
    inside = (xi >= 0) & (xi < w_in) & (yi >= 0) & (yi < h_in)

    xc = np.clip(xi, 0, w_in - 1)
    yc = np.clip(yi, 0, h_in - 1)
    out = img[yc, xc]
    if img.ndim == 3:
        inside = inside[..., None]
    out = np.where(inside, out, fill)
    return out.astype(img.dtype)