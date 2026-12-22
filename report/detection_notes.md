# Detection: second method, fallback and failure cases

All figures below are from **synthetic** images. Replace or extend them with real-photo results.

## Method 1: contours
Canny, dilation, contours, then polygon simplification to 4 points. Fast, but it needs the page
outline to form one closed shape.

## Method 2: Hough lines
1. Downscale to 600 px, remove text with a morphological closing, run Canny.
2. Each edge pixel (x, y) votes for every line rho = x cos(theta) + y sin(theta) through it
   (our NumPy accumulator, 180 angles, 2 px bins).
3. Take up to 12 peaks, suppressing near-duplicates.
4. Combine two pairs of roughly parallel lines and intersect them to get candidate quadrilaterals.
5. Keep convex ones covering over 10% of the image with edge evidence on every side;
   score = (mean edge support)^2 * sqrt(area fraction).

Canny, blur, closing and convexity checks use OpenCV; the Hough transform and quad search are ours.

## Comparison (30 synthetic images, seed 0)
| Method | Success (IoU >= 0.9) | Mean error (px) | Mean IoU | Time (ms) |
|---|---|---|---|---|
| Contour | 30/30 | 2.4 | 0.987 | about 5 |
| Hough | 30/30 | 2.8 | 0.990 | about 19 |

Times depend on the machine.

## Simulated failure cases (successes out of 30)
| Case | Contour | Hough | Brightness fallback | Why |
|---|---|---|---|---|
| Baseline | 30 | 30 | 28 | |
| White on white | 0 | 2 | 0 | Almost no gradient between page and desk |
| Cluttered background | 3 | 23 | 1 | Clutter merges with the outline; long straight sides still collect votes |
| Curled page | 16 | 0 | 30 | Sides are curves, so they are not straight lines |
| Occluded corner | 1 | 30 | 16 | Contour loses the shape; Hough extends the sides and intersects them |

## Fallback
If contours find nothing, the pipeline now tries brightness segmentation (Otsu mask, largest blob,
convex hull) before using the whole frame. It needs a page brighter than its background.
The demo reports which step was used.

## Limitations
White on white stays unsolved. A practical remedy is to ask for a darker background or let the
user drag the corners.
