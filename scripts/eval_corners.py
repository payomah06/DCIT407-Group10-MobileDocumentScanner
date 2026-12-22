"""D5: compare corner detectors against annotated corners.

Usage (from the project root):
    python scripts/eval_corners.py --data data/synthetic --tag synthetic
    python scripts/eval_corners.py --data data/real --tag real
The folder holds the images and corners.json: {"file.jpg": [[x, y] x 4], ...} in pixels.
"""
import argparse, json, sys, time
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import corners as C, metrics as M  # noqa: E402

METHODS = {"contour": C.find_corners_opencv, "hough": C.find_corners_hough,
           "scratch": C.find_corners_scratch}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/synthetic")
    ap.add_argument("--tag", default="synthetic")
    a = ap.parse_args()
    data, out = Path(a.data), Path("results")
    out.mkdir(exist_ok=True)
    truth = json.loads((data / "corners.json").read_text())
    rows = []
    for name, pts in sorted(truth.items()):
        gray = cv2.imread(str(data / name), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            sys.exit(f"cannot read {data / name}")
        gt = C.order_corners(pts)
        for method, detect in METHODS.items():
            start = time.perf_counter()
            try:
                pred = detect(gray)
            except NotImplementedError:
                continue   # scratch Canny not merged yet
            ms = (time.perf_counter() - start) * 1000
            iou = 0.0 if pred is None else M.quad_iou(pred, gt)
            err = float("nan") if pred is None else M.corner_error(pred, gt)
            rows.append(dict(img=name, method=method, found=pred is not None, err=err,
                             iou=iou, success=iou >= 0.9, ms=ms))
    df = pd.DataFrame(rows)
    df.to_csv(out / f"corner_methods_{a.tag}.csv", index=False)
    summary = df.groupby("method").agg(
        images=("img", "count"), success_rate=("success", "mean"), mean_err_px=("err", "mean"),
        median_err_px=("err", "median"), mean_iou=("iou", "mean"), mean_ms=("ms", "mean")).round(3)
    summary.to_csv(out / f"corner_summary_{a.tag}.csv")
    print(summary.to_string())

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for ax, col, title in zip(axes, ["success_rate", "median_err_px", "mean_iou", "mean_ms"],
                              ["Success (IoU >= 0.9)", "Median error (px)", "Mean IoU", "Time (ms)"]):
        summary[col].plot.bar(ax=ax, rot=0, title=title)
        ax.set_xlabel("")
    plt.tight_layout()
    plt.savefig(out / f"corner_comparison_{a.tag}.png", dpi=150)


if __name__ == "__main__":
    main()
