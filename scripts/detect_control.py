"""Negative control for the detector: the same chain on -z, by background brightness and threshold.

    python scripts/detect_control.py

Defects are dark in the raw frames, so they are bright (positive z) after M1. Compact bright-in-original spots
(compact peaks of -z) cannot be defects, so the number the detector finds on -z at a given threshold is a label-free
proxy for how many +z detections are structure or noise rather than defects, and 1 - (-z count) / (+z count) is a
rough precision. Broken down by local background brightness (terciles of the Gaussian background, in gray levels),
because diffraction contrast makes the answer very different in bright and dark regions. It is a proxy, not a
measurement: +z and -z structure need not be statistically alike. (Same idea as polarity_control.py, which counts
bare peaks of z; this one runs the full detect -> segment -> filter chain, so it is the number that matters for the
detections actually written.)

Reads a handful of frames only. Writes data/interim/detect/<id>_control.json (+ sidecar).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from defects import detect, io, preprocess as pp

THRESHOLDS = (3.0, 3.5, 4.0)
NAMES = ("dark third", "middle third", "bright third")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()
    cfg = io.load_config(args.config)
    vid = cfg["dev_clip"]["id"]
    zpath = io.data_dir(cfg, "interim", "pre", f"{vid}.zarr")
    tif = io.data_dir(cfg, "interim", "stabilized", f"{vid}.tif")
    valid_yx = json.loads(Path(str(tif) + ".json").read_text())["stabilization"]["valid_region"]["yx_slice"]
    valid = pp.valid_slices(valid_yx)
    z, raw = io.open_stack(zpath), io.open_stack(tif)
    idx = np.linspace(0, z.shape[0] - 1, args.n_frames).round().astype(int)
    bgs = {int(t): ndi.gaussian_filter(np.asarray(raw[t], np.float32), cfg["preprocess"]["bg_sigma_px"]) for t in idx}
    edges = np.percentile(np.concatenate([bgs[int(t)][valid][::8, ::8].ravel() for t in idx]), [100 / 3, 200 / 3])

    out = {"frames": idx.tolist(), "brightness_tercile_edges_gl": edges.tolist(), "kept_per_frame": {}, "precision_proxy": {}}
    print(f"frames {idx.tolist()}; background tercile edges {edges.round(1).tolist()} gl")
    for thr in THRESHOLDS:
        c = copy.deepcopy(cfg)
        c["detect"]["threshold_snr"] = thr
        c["detect"]["min_seed_depth"] = 0.75 * thr
        c["filters"]["min_snr"] = min(cfg["filters"]["min_snr"], thr)
        counts = {}
        for pol, name in ((1, "pos"), (-1, "neg")):
            tot = np.zeros(3)
            for t in idx:
                r = detect.detect_frame(np.asarray(z[t], np.float32), c, valid, bgs[int(t)], polarity=pol)
                k = r["table"][r["table"]["kept"]]
                tot += np.bincount(np.digitize(k["bg_gl"], edges), minlength=3)
            counts[name] = tot / len(idx)
        out["kept_per_frame"][str(thr)] = {n: {"pos": float(counts["pos"][j]), "neg": float(counts["neg"][j])} for j, n in enumerate(NAMES)}
        out["precision_proxy"][str(thr)] = {n: (float(1 - counts["neg"][j] / counts["pos"][j]) if counts["pos"][j] else None)
                                            for j, n in enumerate(NAMES)}
        print(f"threshold {thr}: +z {counts['pos'].round(1)} | -z {counts['neg'].round(1)} | "
              f"1 - neg/pos {np.round(1 - counts['neg'] / np.maximum(counts['pos'], 1e-9), 2)}   (dark / middle / bright)")
    path = io.data_dir(cfg, "interim", "detect") / f"{vid}_control.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    io.write_sidecar(path, {"detect": cfg["detect"], "segment": cfg["segment"], "filters": cfg["filters"], "thresholds": THRESHOLDS},
                     [zpath, tif])


if __name__ == "__main__":
    main()
