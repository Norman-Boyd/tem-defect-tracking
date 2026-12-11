"""Negative control for POC S2: the same chain on -z, by local background brightness and threshold, for both passes.

    python scripts/poc_s2_control.py [--n-frames 8]

Defects are dark in the raw frames, so they are bright (positive z) after flattening. Compact bright-in-original spots
(compact peaks of -z) cannot be defects, so what the chain finds on -z at a given threshold is a label-free proxy for how
many +z detections are structure or noise (the idea of scripts/detect_control.py, here on the POC ROI). It is a proxy, not
a measurement: +z and -z structure need not be statistically alike. The ignore band is applied to both polarities; each pass
(large: 30 px background; small: 8 px, see configs/poc.yaml) is scored on its own, before the merge.

1. By brightness: +z and -z kept regions per frame and per 1000 px of area, in bins of the local background (gray levels,
   Gaussian at bg_sigma_px of the frame), at the configured threshold. This is what `bright_min_gl` and `reliable_min_gl` rest on.
2. Threshold sweep in the bright part (background >= reliable_min_gl): +z / -z per frame for each pass, and how many of the
   "visible dots" each pass finds on frame 0. Visible dots = compact peaks (min distance 3 px) of the 30 px-flattened frame
   with at least 25 gray levels of contrast, in the bright part and outside the ignore band; found = a kept region within 1 px.

Reads S0's stack and S1's ignore mask; a handful of frames. Writes data/poc/<id>/S2_outlines/control.json (+ sidecar).
"""

import argparse
import copy
import json

import numpy as np
import zarr
from skimage.feature import peak_local_max

from defects import detect, io, preprocess as pp
from defects.poc import common, s2_outlines

EDGES = [80, 90, 100, 110, 120, 130, 145]
NAMES = ["<80", "80-90", "90-100", "100-110", "110-120", "120-130", "130-145", ">145"]
THRESHOLDS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
CONTRAST_CLASSES = [(25, 35), (35, 50), (50, 1e9)]
PASSES = ("large", "small")


def pass_config(poc: dict, scale: str, thr: float | None = None) -> dict:
    p = copy.deepcopy(poc)
    if thr is not None:
        p["detect"]["threshold_snr"] = thr
    return s2_outlines.build_config(p, scale=scale)


def regions(z, bg, cfg, ignore_mask, polarity):
    """detect_frame kept-region table (outside the ignore band), and its label image."""
    out = detect.detect_frame(z, cfg, None, bg, polarity=polarity)
    t = out["table"]
    t = t[t["kept"]]
    iy, ix = np.round(t["y"]).astype(int).clip(0, z.shape[0] - 1), np.round(t["x"]).astype(int).clip(0, z.shape[1] - 1)
    return t[ignore_mask[iy, ix] == 0], out["kept"]


def ratio(neg: float, pos: float) -> str:
    return " n/a" if pos == 0 else f"{neg / pos:4.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--n-frames", type=int, default=8)
    args = ap.parse_args()
    poc = common.load_config(args.config)
    stack = io.open_stack(common.stage_dir(poc, "S0") / "stack.zarr")
    ignore_mask = zarr.open_array(common.stage_dir(poc, "S1") / "ignore_mask.zarr", mode="r")[:]
    idx = [int(k) for k in np.linspace(0, stack.shape[0] - 1, args.n_frames).round()]
    d = poc["detect"]
    frames = {k: np.asarray(stack[k], np.float32) for k in idx}
    bgs = {k: pp.gaussian_background(f, d["bg_sigma_px"]) for k, f in frames.items()}
    area_k = np.mean([np.bincount(np.digitize(bgs[k].ravel(), EDGES), minlength=len(NAMES)) for k in idx], axis=0) / 1000
    out = {"frames": idx, "edges_gl": EDGES, "area_px_thousands": dict(zip(NAMES, area_k.round(2).tolist())),
           "by_brightness": {}, "sweep": {}}
    print(f"frames {idx}; share of the ROI by background (gl): " + ", ".join(f"{n} {100 * a / area_k.sum():.0f}%" for n, a in zip(NAMES, area_k)))

    zs = {}
    for scale in PASSES:
        c = pass_config(poc, scale)
        zs[scale] = {k: pp.normalize(pp.flatten(frames[k], c["preprocess"]), c["preprocess"])[0] for k in idx}

    print(f"\n1. by brightness, threshold {d['threshold_snr']}: +z / -z per frame (neg/pos), density per 1000 px of area")
    for scale in PASSES:
        c = pass_config(poc, scale)
        tot = {1: np.zeros(len(NAMES)), -1: np.zeros(len(NAMES))}
        for k in idx:
            for pol in (1, -1):
                t, _ = regions(zs[scale][k], bgs[k], c, ignore_mask, pol)
                tot[pol] += np.bincount(np.digitize(t["bg_gl"], EDGES), minlength=len(NAMES))
        pos, neg = tot[1] / len(idx), tot[-1] / len(idx)
        out["by_brightness"][scale] = {n: {"pos": float(pos[j]), "neg": float(neg[j]), "pos_density": float(pos[j] / area_k[j]),
                                           "neg_density": float(neg[j] / area_k[j])} for j, n in enumerate(NAMES)}
        print(f"  {scale} pass:")
        for j, n in enumerate(NAMES):
            print(f"    {n:>8}: {pos[j]:5.1f} / {neg[j]:5.1f} ({ratio(neg[j], pos[j])})   density +z {pos[j] / area_k[j]:.2f}  -z {neg[j] / area_k[j]:.2f}")

    # visible dots on frame 0: compact dark peaks of the 30 px-flattened frame, in the bright part, outside the ignore band
    r0 = pp.flatten(frames[idx[0]], pass_config(poc, "large")["preprocess"])
    pk = peak_local_max(r0, min_distance=3, threshold_abs=CONTRAST_CLASSES[0][0], exclude_border=True)
    pk = pk[(bgs[idx[0]][pk[:, 0], pk[:, 1]] >= d["reliable_min_gl"]) & (ignore_mask[pk[:, 0], pk[:, 1]] == 0)]
    contrast = r0[pk[:, 0], pk[:, 1]]
    classes = [(contrast >= a) & (contrast < b) for a, b in CONTRAST_CLASSES]
    print(f"\n2. bright part (background >= {d['reliable_min_gl']} gl), per frame: +z / -z, and visible dots found on frame {idx[0]} "
          f"(of {len(pk)}: " + ", ".join(f"{int(m.sum())} at {a}-{'inf' if b > 1e8 else b} gl" for (a, b), m in zip(CONTRAST_CLASSES, classes)) + ")")
    for scale in PASSES:
        print(f"  {scale} pass:")
        out["sweep"][scale] = {}
        for thr in THRESHOLDS:
            c = pass_config(poc, scale, thr)
            tot = {1: 0.0, -1: 0.0}
            hit = np.zeros(len(pk), bool)
            for k in idx:
                for pol in (1, -1):
                    t, lab = regions(zs[scale][k], bgs[k], c, ignore_mask, pol)
                    tot[pol] += int((t["bg_gl"] >= d["reliable_min_gl"]).sum())
                    if pol == 1 and k == idx[0]:
                        lab = np.asarray(detect.detect_frame(zs[scale][k], c, None, bgs[k])["kept"])
                        hit = np.array([lab[max(a - 1, 0):a + 2, max(b - 1, 0):b + 2].max() > 0 for a, b in pk])
            pos, neg = tot[1] / len(idx), tot[-1] / len(idx)
            by_class = [int(hit[m].sum()) for m in classes]
            out["sweep"][scale][str(thr)] = {"pos": pos, "neg": neg, "dots_found": int(hit.sum()), "dots_found_by_contrast_class": by_class}
            print(f"    threshold {thr}: {pos:6.1f} / {neg:6.1f} ({ratio(neg, pos)})   dots found {int(hit.sum()):3d}/{len(pk)}  "
                  + " / ".join(f"{b}/{int(m.sum())}" for b, m in zip(by_class, classes)))
    out["visible_dots"] = {"n": int(len(pk)), "by_contrast_class": [int(m.sum()) for m in classes]}

    path = common.stage_dir(poc, "S2") / "control.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    io.write_sidecar(path, {"detect": d, "thresholds": THRESHOLDS, "edges_gl": EDGES},
                     [common.stage_dir(poc, "S0") / "stack.zarr", common.stage_dir(poc, "S1") / "ignore_mask.zarr"])
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
