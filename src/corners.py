"""Stage 1b: find the 4 page corners and order them TL, TR, BR, BL."""
import cv2
import numpy as np

from .edges import canny


def order_corners(pts):
    """Order 4 points as TL, TR, BR, BL (sum / diff trick)."""
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    d = np.diff(pts, axis=1).ravel()   # y - x
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)],
                     pts[np.argmax(s)], pts[np.argmax(d)]], dtype=np.float32)


def find_corners_opencv(gray):
    """Baseline: Canny -> contours -> approxPolyDP. Returns ordered (4,2) or None."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)
    return _quad_from_edges(edges, gray.size)


def _quad_from_edges(edges, image_size):
    """Largest contour that simplifies to 4 points and covers over 10% of the image."""
    cnts, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:5]:
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.1 * image_size:
            return order_corners(approx)
    return None   # caller decides fallback (log this: it's a failure case)


# ---------------- Method 2: Hough lines and their intersections (D3) ----------------

def _hough_lines(edges, n_lines=12, rho_res=2.0, n_theta=180):
    """Hough transform in NumPy. Returns up to n_lines (rho, theta), strongest first.

    Every edge pixel votes for all lines rho = x cos(theta) + y sin(theta) through it.
    """
    ys, xs = np.nonzero(edges)
    if len(xs) == 0:
        return []
    thetas = np.arange(n_theta) * np.pi / n_theta
    diag = np.hypot(*edges.shape)
    n_rho = int(2 * diag / rho_res) + 1
    rho = np.outer(xs, np.cos(thetas)) + np.outer(ys, np.sin(thetas))
    r_idx = np.round((rho + diag) / rho_res).astype(np.int64)
    flat = (r_idx * n_theta + np.arange(n_theta)).ravel()
    acc = np.bincount(flat, minlength=n_rho * n_theta)[:n_rho * n_theta].reshape(n_rho, n_theta)

    min_votes = 0.08 * min(edges.shape)
    rr, tt = np.indices(acc.shape)
    lines = []
    for _ in range(n_lines):
        r, t = np.unravel_index(np.argmax(acc), acc.shape)
        if acc[r, t] < min_votes:
            break
        rho_v, th = r * rho_res - diag, thetas[t]
        lines.append((rho_v, th))
        # Suppress near-duplicates. theta wraps at 180 degrees, where rho changes sign.
        dt = np.abs(tt - t)
        same = (dt <= 8) & (np.abs(rr * rho_res - diag - rho_v) <= 20)
        wrapped = (n_theta - dt <= 8) & (np.abs(rr * rho_res - diag + rho_v) <= 20)
        acc[same | wrapped] = 0
    return lines


def _angle_between(t1, t2):
    d = abs(t1 - t2) % np.pi
    return min(d, np.pi - d)


def _intersect(l1, l2):
    A = np.array([[np.cos(l1[1]), np.sin(l1[1])], [np.cos(l2[1]), np.sin(l2[1])]])
    if abs(np.linalg.det(A)) < 0.3:   # nearly parallel
        return None
    return np.linalg.solve(A, np.array([l1[0], l2[0]]))


def _edge_support(quad, edge_map, samples=100):
    """Fraction of each side of quad that lies on an edge pixel."""
    h, w = edge_map.shape
    t = np.linspace(0.02, 0.98, samples)[None, :, None]
    pts = quad[:, None, :] * (1 - t) + np.roll(quad, -1, axis=0)[:, None, :] * t
    x = np.clip(np.round(pts[..., 0]).astype(int), 0, w - 1)
    y = np.clip(np.round(pts[..., 1]).astype(int), 0, h - 1)
    return (edge_map[y, x] > 0).mean(axis=1)


def find_corners_hough(gray, max_side=600):
    """Method 2: Canny edges -> Hough lines -> intersections -> best quadrilateral.

    Unlike contours, this does not need the page outline to be one closed curve, so it
    can bridge gaps and recover a corner that is hidden. Returns ordered (4, 2) float32
    corners, or None if no four lines form a believable page.
    """
    scale = min(1.0, max_side / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    # Closing removes dark text, so letters do not flood the accumulator.
    small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    edges = cv2.Canny(cv2.GaussianBlur(small, (5, 5), 0), 30, 90)
    lines = _hough_lines(edges)
    thick = cv2.dilate(edges, np.ones((5, 5), np.uint8))
    h, w = small.shape

    # Pairs of roughly parallel lines (opposite sides of a page under perspective).
    pairs = [(a, b) for i, a in enumerate(lines) for b in lines[i + 1:]
             if _angle_between(a[1], b[1]) < np.radians(30)]
    best, best_score = None, 0.0
    for i, (a, b) in enumerate(pairs):
        for c, d in pairs[i + 1:]:
            if min(_angle_between(x[1], y[1]) for x in (a, b) for y in (c, d)) < np.radians(45):
                continue
            pts = [_intersect(a, c), _intersect(a, d), _intersect(b, d), _intersect(b, c)]
            if any(p is None for p in pts):
                continue
            quad = np.array(pts)
            if (quad < -0.02 * max(h, w)).any() or (quad > [1.02 * w, 1.02 * h]).any():
                continue
            quad32 = quad.astype(np.float32)
            area = cv2.contourArea(quad32) / (h * w)
            if area < 0.1 or not cv2.isContourConvex(quad32):
                continue
            support = _edge_support(quad, thick)
            if support.min() < 0.35:   # every side needs real evidence
                continue
            score = support.mean() ** 2 * np.sqrt(area)
            if score > best_score:
                best, best_score = quad, score
    return None if best is None else order_corners(best / scale)


# ---------------- Contours on our own Canny (waits for D2) ----------------

def find_corners_scratch(gray):
    """Scratch edges.canny() -> contours -> quadrilateral.

    Raises NotImplementedError until canny() exists; the pipeline then falls back to OpenCV.
    Contour tracing and polygon fitting still use OpenCV.
    """
    edge_map = canny(cv2.GaussianBlur(gray, (5, 5), 0), 50, 150)
    edge_map = (np.asarray(edge_map) > 0).astype(np.uint8) * 255
    edge_map = cv2.dilate(edge_map, np.ones((3, 3), np.uint8), iterations=2)
    return _quad_from_edges(edge_map, gray.size)


# ---------------- Fallback when no quadrilateral is found (D4) ----------------

def find_page_fallback(gray):
    """Last attempt before using the whole frame: segment the bright page by brightness.

    Otsu mask -> largest blob -> convex hull (ignores bites taken by fingers or objects)
    -> 4-point polygon, else the minimum-area rectangle. Returns None if not believable.
    """
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
    if not 0.15 * gray.size < cv2.contourArea(hull) < 0.95 * gray.size:
        return None
    peri = cv2.arcLength(hull, True)
    for eps in (0.02, 0.03, 0.05):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return order_corners(approx)
    box = cv2.boxPoints(cv2.minAreaRect(hull))
    box = np.clip(box, 0, [gray.shape[1] - 1, gray.shape[0] - 1])
    if cv2.contourArea(hull) < 0.8 * cv2.contourArea(box.astype(np.float32)):
        return None
    return order_corners(box)
