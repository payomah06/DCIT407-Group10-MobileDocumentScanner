# Geometry — hand-off notes (Splendid RR)

## Interpolation comparison (Task 2)
30 synthetic images, ground-truth corners, fixed A4 target.

| Sampling | PSNR (dB) | SSIM | Time (ms/image) |
|---|---:|---:|---:|
| Bilinear | 14.431 | 0.850 | ~149 |
| Nearest  | 14.050 | 0.775 | ~60  |

- max grey-level difference between warps: 154.6
- Nearest is ~2x faster but aliases thin text (lower SSIM).
- Outputs: `results/interpolation.csv`, `results/interpolation_crop.png`, `scripts/interpolation_speed.py`.

## Speed investigation (Task 4)
OpenCV `warpPerspective` (~2 ms) is written in C++ with SIMD and optimised remap paths.
The scratch warp is vectorised NumPy but allocates several full-image arrays per call
(meshgrid, homography multiply, divide, floor/cast, gather), so it is memory-bound and
pays Python-level orchestration overhead. Slower is expected; the point is understanding.

## Homography Q&A (Task 5, shared with Eetpanford)
The homography is a 3x3 matrix with 8 degrees of freedom (scale is irrelevant) that maps
points on one plane to another under a perspective camera. Four point correspondences —
the four detected page corners — determine it uniquely via the 8 linear equations in the
DLT. It encodes rotation, translation and perspective foreshortening; the third row
produces the perspective divide (x, y) -> (x/w, y/w). To rectify the page we solve H
mapping detected corners to the A4 rectangle, invert it, and for each output pixel gather
from the source — inverse sampling avoids holes.
