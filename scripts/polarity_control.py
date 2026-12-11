"""Polarity control for the preprocessed stack: a label-free look at where defects can be seen at all.

    python scripts/polarity_control.py

Defects are dark in the raw frames, so they are bright (positive z) after preprocessing. Compact peaks of -z
(bright-in-original spots) cannot be defects. So for each z threshold, the count of -z peaks is a proxy for
how many +z peaks are structure or noise rather than defects, and (+ - -) / + is a rough precision. Broken
down by local background brightness, because diffraction contrast makes the answer very different in bright
and dark regions. It is a proxy, not a measurement: +z and -z structure need not be statistically alike.
Reads a handful of frames only. Writes data/interim/pre/<id>_polarity_control.json (+ sidecar).
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max

from defects import io

THRESHOLDS = (2, 3, 4, 5)
NAMES = ("dark third", "middle third", "bright third")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    zpath = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    y0, y1, x0, x1 = json.loads(Path(str(tif) + ".json").read_text())["stabilization"]["valid_region"]["yx_slice"]
    sl = (slice(y0 + 3, y1 - 3), slice(x0 + 3, x1 - 3))
    z, s = io.open_stack(zpath), io.open_stack(tif)
    idx = np.linspace(0, z.shape[0] - 1, args.n_frames).round().astype(int)
    bgs = [ndi.gaussian_filter(np.asarray(s[i], np.float32), cfg["preprocess"]["bg_sigma_px"])[sl] for i in idx]
    q = np.percentile(np.concatenate([b[::8, ::8].ravel() for b in bgs]), [33.3, 66.7])

    counts = {n: {t: [0, 0] for t in THRESHOLDS} for n in (*NAMES, "all")}
    for i, b in zip(idx, bgs):
        f, grp = np.asarray(z[i])[sl], np.digitize(b, q)
        for t in THRESHOLDS:
            for k, sign in ((0, 1), (1, -1)):
                pk = peak_local_max(sign * f, min_distance=2, threshold_abs=t, exclude_border=False)
                counts["all"][t][k] += len(pk)
                g = grp[pk[:, 0], pk[:, 1]]
                for gi, n in enumerate(NAMES):
                    counts[n][t][k] += int((g == gi).sum())
    nf = len(idx)
    res = {"frames": idx.tolist(), "brightness_tercile_edges_gl": q.tolist(), "peaks_per_frame": {}}
    print(f"regional maxima (min_distance 2 px) per frame, mean over {nf} frames {idx.tolist()}")
    print(f"{'':14s}" + "".join(f"   z>{t}:    +     -   (+-)/+" for t in THRESHOLDS))
    for n in (*NAMES, "all"):
        row = f"{n:14s}"
        res["peaks_per_frame"][n] = {}
        for t in THRESHOLDS:
            p, m = counts[n][t][0] / nf, counts[n][t][1] / nf
            prec = (p - m) / p if p else float("nan")
            res["peaks_per_frame"][n][str(t)] = {"pos": p, "neg": m, "precision_proxy": prec}
            row += f"   {p:8.0f} {m:5.0f} {prec:7.2f}"
        print(row)
    out = io.data_dir(cfg, "interim", "pre", f"{vid}_polarity_control.json")
    out.write_text(json.dumps(res, indent=2))
    io.write_sidecar(out, {"thresholds": THRESHOLDS, "min_distance_px": 2, "n_frames": nf}, [tif, zpath])


if __name__ == "__main__":
    main()
