"""D2: compare scratch canny() against cv2.Canny (pixel agreement and time).

Usage (from the project root):
    python scripts/eval_edges.py
Writes raw per-image rows to results/edges_comparison.csv.
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.edges import canny  # noqa: E402
from src.synthetic import make_sample  # noqa: E402


def main():
    rows = []
    for i in range(5):
        img = cv2.resize(make_sample(np.random.default_rng(i))[0], (640, 480),
                         interpolation=cv2.INTER_AREA)
        for low, high in [(50, 150), (30, 90)]:
            t = time.perf_counter()
            ref = cv2.Canny(img, low, high)
            ms_cv = (time.perf_counter() - t) * 1000
            t = time.perf_counter()
            got = canny(img, low, high)
            ms_scratch = (time.perf_counter() - t) * 1000
            tp = np.count_nonzero((got > 0) & (ref > 0))
            f1 = 2 * tp / (np.count_nonzero(got) + np.count_nonzero(ref))
            rows.append(dict(img=i, low=low, high=high,
                             pixel_agreement=(got == ref).mean(), f1=f1,
                             edges_cv2=np.count_nonzero(ref),
                             edges_scratch=np.count_nonzero(got),
                             ms_cv2=ms_cv, ms_scratch=ms_scratch))
    df = pd.DataFrame(rows)
    out = Path("results")
    out.mkdir(exist_ok=True)
    df.to_csv(out / "edges_comparison.csv", index=False)
    print(df.groupby(["low", "high"])[
        ["pixel_agreement", "f1", "ms_cv2", "ms_scratch"]].mean().round(3))
    print(f"wrote {out / 'edges_comparison.csv'}")


if __name__ == "__main__":
    main()
