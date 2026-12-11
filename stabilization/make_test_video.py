"""Generate a synthetic TEM-like test video: a static speckle background with
(a) slow global drift, (b) a mild non-uniform bend (simulating foil bending),
and (c) one small independently-moving blob (simulating a defect). Used to
validate stabilize.py end-to-end before pointing it at real data."""

import numpy as np
import cv2
from scipy import ndimage as ndi

rng = np.random.default_rng(0)

H, W = 256, 256
N = 40

base = rng.normal(0, 1, (H, W)).astype(np.float32)
base = ndi.gaussian_filter(base, sigma=1.5)
for _ in range(30):
    y, x = rng.integers(20, H - 20), rng.integers(20, W - 20)
    r = rng.integers(3, 8)
    yy, xx = np.ogrid[:H, :W]
    mask = (yy - y) ** 2 + (xx - x) ** 2 < r**2
    base[mask] += rng.uniform(-40, 40)
base = 128 + 40 * (base - base.mean()) / base.std()

yy_grid, xx_grid = np.mgrid[0:H, 0:W].astype(np.float32)

frames = []
true_drift = []
blob_positions = []

blob_y0, blob_x0 = 60.0, 60.0
blob_vy, blob_vx = 2.0, 1.3

for i in range(N):
    drift_y = 3.0 * np.sin(i / 8.0) + 0.4 * i
    drift_x = 0.2 * i + 2.0 * np.cos(i / 6.0)
    # Gentle, monotonic single-direction bend (quadratic in normalized position),
    # representative of mild foil bending -- NOT a multi-cycle oscillation, which
    # a low-order polynomial bulk-field fit cannot represent and shouldn't be
    # expected to.
    bend_amp = 2.5
    t = i / N
    ny = yy_grid / H - 0.5
    nx = xx_grid / W - 0.5
    bend_y = bend_amp * (nx**2) * t
    bend_x = bend_amp * (ny**2) * t

    map_x = (xx_grid + drift_x + bend_x).astype(np.float32)
    map_y = (yy_grid + drift_y + bend_y).astype(np.float32)
    frame = cv2.remap(base, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)

    by = blob_y0 + blob_vy * i + (5 if i % 7 == 0 else 0)
    bx = blob_x0 + blob_vx * i
    yy_b, xx_b = np.ogrid[:H, :W]
    blob_mask = np.exp(-(((yy_b - by) ** 2 + (xx_b - bx) ** 2) / (2 * 4.0**2)))
    frame = frame + 60 * blob_mask

    noise = rng.normal(0, 3, (H, W))
    frame = np.clip(frame + noise, 0, 255).astype(np.uint8)

    frames.append(frame)
    true_drift.append((drift_y, drift_x))
    blob_positions.append((by, bx))

out_path = "test_video.mp4"
writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H), isColor=False)
for f in frames:
    writer.write(f)
writer.release()

np.save("test_true_drift.npy", np.array(true_drift))
np.save("test_blob_positions.npy", np.array(blob_positions))
print(f"Wrote {out_path}, {N} frames, {W}x{H}")
