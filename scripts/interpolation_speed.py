import os, sys, json, time
os.chdir(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
sys.path.insert(0, os.getcwd())
import cv2, numpy as np, pandas as pd
from src.synthetic import PW, PH
from src.corners import order_corners
from src.homography import (solve_homography, warp_inverse_bilinear,
                            warp_inverse_nearest)
from src import metrics as M

DATA = 'data/synthetic'
gt_corners = json.load(open(f'{DATA}/corners.json'))
names = sorted(gt_corners)
dst = np.float32([[0, 0], [PW-1, 0], [PW-1, PH-1], [0, PH-1]])

rows = []
for n in names:
    gray = cv2.imread(f'{DATA}/{n}', 0)
    clean = cv2.imread(f"{DATA}/{n.replace('img','clean')}", 0)
    c = order_corners(gt_corners[n])
    H = solve_homography(c, dst)
    t = time.perf_counter(); w_bil = warp_inverse_bilinear(gray, H, PW, PH); t_bil = time.perf_counter()-t
    t = time.perf_counter(); w_nn  = warp_inverse_nearest(gray, H, PW, PH);  t_nn  = time.perf_counter()-t
    rows.append(dict(img=n,
        psnr_bil=M.psnr(w_bil, clean), ssim_bil=M.ssim(w_bil, clean),
        psnr_nn=M.psnr(w_nn, clean),   ssim_nn=M.ssim(w_nn, clean),
        max_diff=int(np.abs(w_bil.astype(int)-w_nn.astype(int)).max()),
        ms_bil=t_bil*1e3, ms_nn=t_nn*1e3))
interp = pd.DataFrame(rows)
print(interp.mean(numeric_only=True).round(3))
os.makedirs('results', exist_ok=True)
interp.to_csv('results/interpolation.csv', index=False)
