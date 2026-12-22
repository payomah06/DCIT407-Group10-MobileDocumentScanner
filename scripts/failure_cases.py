"""D4: failure-case gallery for the corner detectors.

Usage (from the project root):
    python scripts/failure_cases.py                    # simulated hard cases
    python scripts/failure_cases.py --photos data/real # plus real photos in a folder
Green = contour, red = Hough, blue = brightness fallback.
"""
import argparse, sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import corners as C, metrics as M  # noqa: E402
from src.synthetic import make_sample  # noqa: E402

METHODS = [("contour", C.find_corners_opencv, (0, 200, 0)),
           ("hough", C.find_corners_hough, (0, 0, 255)),
           ("fallback", C.find_page_fallback, (255, 0, 0))]


def cases(seed):
    """Yield (name, image, true corners). Each case spoils the same synthetic page."""
    img, _, _, gt = make_sample(np.random.default_rng(seed))
    h, w = img.shape
    mask = np.zeros((h, w), np.uint8)
    cv2.fillConvexPoly(mask, gt.astype(np.int32), 1)
    rng = np.random.default_rng(seed + 100)
    yield "baseline", img, gt

    white = img.copy()
    white[mask == 0] = np.clip(rng.normal(215, 4, (mask == 0).sum()), 0, 255)
    yield "white_on_white", white, gt

    clutter = img.copy()
    layer = img.copy()
    for _ in range(60):
        p = (int(rng.integers(w)), int(rng.integers(h)))
        q = (p[0] + int(rng.integers(-300, 300)), p[1] + int(rng.integers(-300, 300)))
        shade = int(rng.integers(0, 256))
        if rng.random() < 0.5:
            cv2.line(layer, p, q, shade, int(rng.integers(3, 14)))
        else:
            cv2.rectangle(layer, p, q, shade, -1)
    clutter[mask == 0] = layer[mask == 0]
    yield "cluttered", clutter, gt

    # Curl: bow the image sideways in a smooth wave. True corners stay where they are.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    top, bottom = gt[:, 1].min(), gt[:, 1].max()
    shift = 45 * np.sin(np.pi * np.clip((yy - top) / (bottom - top), 0, 1))
    yield "curled", cv2.remap(img, (xx - shift).astype(np.float32), yy, cv2.INTER_LINEAR), gt

    hidden = img.copy()
    x, y = gt[2].astype(int)   # something dark over the bottom-right corner
    cv2.circle(hidden, (int(x), int(y)), 90, 35, -1)
    yield "occluded_corner", hidden, gt


def panel(name, gray, gt):
    vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    notes = []
    for i, (label, detect, colour) in enumerate(METHODS):
        pred = detect(gray)
        if pred is not None:
            cv2.polylines(vis, [pred.astype(np.int32)], True, colour, max(2, 8 - 3 * i))
        if pred is None:
            notes.append(f"{label}: none")
        elif gt is None:
            notes.append(f"{label}: found")
        else:
            notes.append(f"{label}: IoU {M.quad_iou(pred, gt):.2f}")
    vis = cv2.resize(vis, (640, int(640 * vis.shape[0] / vis.shape[1])))
    vis = cv2.copyMakeBorder(vis, 60, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for row, text in enumerate([name, " | ".join(notes)]):
        cv2.putText(vis, text, (8, 24 + 26 * row), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    print(f"{name:20s}", " | ".join(notes))
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path("results/failures")
    out.mkdir(parents=True, exist_ok=True)
    items = list(cases(a.seed))
    if a.photos:
        for p in sorted(Path(a.photos).iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((p.stem, cv2.imread(str(p), cv2.IMREAD_GRAYSCALE), None))
    for name, gray, gt in items:
        cv2.imwrite(str(out / f"{name}.jpg"), panel(name, gray, gt))
    success_table()


def success_table(n=30):
    """Count successes (IoU >= 0.9) over n random pages per case."""
    wins = {}
    for seed in range(n):
        for name, gray, gt in cases(seed):
            row = wins.setdefault(name, dict.fromkeys([m[0] for m in METHODS], 0))
            for label, detect, _ in METHODS:
                pred = detect(gray)
                row[label] += pred is not None and M.quad_iou(pred, gt) >= 0.9
    lines = ["case," + ",".join(m[0] for m in METHODS)]
    lines += [f"{name}," + ",".join(str(int(v)) for v in row.values()) for name, row in wins.items()]
    Path("results/failure_success_of_30.csv").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
