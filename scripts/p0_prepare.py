"""P0: tables, instances and splits for the two external datasets (POC_PLAN.md).

    python scripts/p0_prepare.py                 # both datasets, about 3 min
    python scripts/p0_prepare.py fecral          # or: shen

Reads  data/external/fecral_stem/datasets.zip              Jacobs et al. 2022 (read from the zip, nothing extracted)
       data/external/shen_insitu/Training_and_Testing_Dataset/{TEST,TRAIN}/   Shen et al. 2021 frames and boxes
Writes data/interim/p0/fecral/images.parquet        one row per image: group, pixel size, split, near-duplicate score
                              instances.parquet     one row per labeled defect (polygon kept as JSON), class kept as a side column
                              components.parquet    connected components of the union mask: GT instances inside, watershed pieces
                              neardup_pairs.parquet image pairs with max normalized cross-correlation > 0.3
                              summary.json          the numbers quoted in DATASET.md and the P0 report
       data/interim/p0/shen/frames.parquet, boxes.parquet, summary.json
       data/processed/p0/splits.json                the frozen split definition (small; kept in git)
each with a .json sidecar (parameters, git commit).

Decisions the data forced (details in data/external/*/DATASET.md):
  * Which FeCrAl variant: `dataset2_expanded_initial_split` (182 images, second labeling group, 160 train / 22 val in Jacobs
    et al.'s folder). Its 22 `val` images are byte-for-byte the same list as in the two smaller "initial split" variants
    and are what Jacobs et al. report as the test set (their Table 2), so they are the published test set here.
    The expanded set is the only variant with enough training images for the 10/50/100 learning curve.
  * The labels are COCO polygons, one per defect, not pixel masks. They are the instances. The plan's connected components +
    watershed is therefore run as a check on those instances, not as the source of them (and its parameters are tuned
    against them on the training images only).
  * No validation split is published, so 20 images are carved from the published training images, in clusters of
    near-duplicate images so that no cluster straddles train and validation.
"""

import argparse
import hashlib
import itertools
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from defects import instances as ins
from defects import io

ZIP = "data/external/fecral_stem/datasets.zip"
VARIANT = "dataset2_expanded_initial_split"
SEED = 0
VAL_N = 20
NEARDUP_NCC = 0.5           # max normalized cross-correlation (shifts allowed) above which two images are treated as the same field
NCC_SIDE = 256              # images are downsampled to this side for the correlation
NCC_BG_SIGMA = 12           # px at NCC_SIDE, removes the slow background before correlating
WS_GRID = {"h": [0.5, 1.0, 1.5, 2.0, 3.0], "min_piece_px": [4, 10]}
LEARNING_CURVE = (10, 50, 100)

# canonical group, regex on the file name, nm per pixel. Pixel sizes are Table 10 of Jacobs et al. (SI, Cell Rep. Phys. Sci. 2022);
# a group is the image series / ROI / microscope session, the finest level the file names support.
# "dalong" images are byte-identical or near-identical copies of BF X500K images, hence one group.
GROUPS = [
    ("0501_300kx", r"^0501_300kx", 0.478516),
    ("2501_300kx", r"^2501_300kx", 0.478516),
    ("5401_300kx", r"^5401_300kx", 0.478516),
    ("K713_300kx", r"^K713_300kx", 0.478516),
    ("map_70kx", r"^map\d+_70kx", 0.880523),
    ("ROI_100kx", r"^\dROI_100kx_4100CL_foil", 0.869141),
    ("g_back_mid_front", r"^g[12]_", 0.141602),
    ("grain_500kx", r"^200kV_500kx_p2nm_8cmCL_grain", 0.283203),
    ("grid1_roi1_500kx", r"^grid1_roi1_500kx", 0.283203),
    ("grid1_roi2_500kx", r"^grid1_roi2_500kx", 0.283203),
    ("BF_X500K", r"^(BF X500K|dalong)", 0.283203),
]
SHEN = {
    "root": "data/external/shen_insitu/Training_and_Testing_Dataset",
    "shape": (962, 1344),
    "px_per_nm": 2.6884,      # Shen et al. 2021, Experimental methods
    "dpa0": 0.8534, "dpa_per_frame": 0.00140,   # their Eq. 1 (frame number 0..1175 -> 0.85..2.5 dpa)
}


def group_of(fn: str) -> tuple[str, float]:
    for g, rx, nm in GROUPS:
        if re.search(rx, fn):
            return g, nm
    raise ValueError(f"no group for {fn}")


# ---------------------------------------------------------------- FeCrAl

def _prep_ncc(im: np.ndarray) -> np.ndarray:
    im = cv2.resize(im, (NCC_SIDE, NCC_SIDE), interpolation=cv2.INTER_AREA).astype(np.float32)
    im = im - cv2.GaussianBlur(im, (0, 0), NCC_BG_SIGMA)
    return (im - im.mean()) / (im.std() + 1e-6)


def ncc_matrix(ims: list[np.ndarray]) -> np.ndarray:
    """Max over circular shifts of the normalized cross-correlation between every pair of (downsampled, flattened) images."""
    F = np.stack([np.fft.rfft2(_prep_ncc(i)) for i in ims])
    n = len(ims)
    out = np.zeros((n, n), np.float32)
    for i in range(n):
        cc = np.fft.irfft2(F[i][None] * np.conj(F), s=(NCC_SIDE, NCC_SIDE)) / NCC_SIDE**2
        out[i] = cc.reshape(n, -1).max(1)
    np.fill_diagonal(out, 1.0)
    return out


def _ellipse(poly: np.ndarray) -> tuple[float, float, float, float, float]:
    (cx, cy), (a, b), ang = cv2.fitEllipse(poly.astype(np.float32))
    return cx, cy, max(a, b), min(a, b), ang


def _clusters(n: int, edges: list[tuple[int, int]]) -> list[list[int]]:
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    out = {}
    for i in range(n):
        out.setdefault(find(i), []).append(i)
    return list(out.values())


def fecral(cfg: dict, out: Path) -> tuple[dict, list]:
    z = zipfile.ZipFile(io.REPO_ROOT / ZIP)
    ann = {s: json.loads(z.read(f"datasets/{VARIANT}/annotations/{s}.json")) for s in ("train", "val")}
    cats = {c["id"]: c["name"] for c in ann["train"]["categories"]}
    assert cats == {1: "100", 2: "111", 3: "bd"}, cats
    cls_name = {1: "loop100", 2: "loop111", 3: "black_dot"}

    img_rows, inst_rows, imgs, raw_hash = [], [], {}, {}
    for pub in ("train", "val"):
        by_img = {}
        for a in ann[pub]["annotations"]:
            by_img.setdefault(a["image_id"], []).append(a)
        for im in ann[pub]["images"]:
            fn = im["file_name"]
            assert fn not in imgs, f"duplicate file name {fn}"
            raw = z.read(f"datasets/{VARIANT}/{pub}/{fn}")
            gray = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
            assert gray.shape == (im["height"], im["width"])
            imgs[fn] = gray
            raw_hash[fn] = hashlib.md5(raw).hexdigest()
            g, nm = group_of(fn)
            img_rows.append({"image": fn, "published_split": pub, "group": g, "nm_per_px": nm, "h": im["height"], "w": im["width"],
                             "bytes_md5": raw_hash[fn], "n_instances": len(by_img[im["id"]]), "mean_gl": float(gray.mean())})
            polys = [np.array(a["segmentation"][0], np.float64).reshape(-1, 2) for a in by_img[im["id"]]]
            labels, cover, st = ins.rasterize_instances(polys, gray.shape)
            union = labels > 0
            cc, ncomp = ndi.label(union, structure=np.ones((3, 3)))
            first = np.array([np.argmax(labels.ravel() == i + 1) if st["visible_px"][i] else -1 for i in range(len(polys))])
            comp_of = np.where(first >= 0, cc.ravel()[np.maximum(first, 0)], 0)
            for i, (a, p) in enumerate(zip(by_img[im["id"]], polys)):
                area_poly = ins.polygon_area(p)
                cx, cy, major, minor, ang = _ellipse(p)
                x0, y0, x1, y1 = p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()
                inside = x0 >= 0 and y0 >= 0 and x1 <= im["width"] and y1 <= im["height"]
                inst_rows.append({
                    "image": fn, "inst": i, "category_id": a["category_id"], "cls": cls_name[a["category_id"]], "n_vertices": len(p),
                    "cx": cx, "cy": cy, "major_px": major, "minor_px": minor, "angle_deg": ang,
                    "area_px": area_poly, "eq_diam_px": 2 * np.sqrt(area_poly / np.pi),
                    "bbox_w_px": x1 - x0, "bbox_h_px": y1 - y0,
                    "area_clipped_px": int(st["area_px"][i]), "outside_image": not inside,
                    "overlap_px": int(st["overlap_px"][i]), "visible_px": int(st["visible_px"][i]),
                    "comp": int(comp_of[i]), "polygon": json.dumps(np.round(p, 2).tolist()),
                })
    images = pd.DataFrame(img_rows)
    inst = pd.DataFrame(inst_rows)
    inst = inst.merge(images[["image", "nm_per_px"]], on="image")
    inst["eq_diam_nm"] = inst.eq_diam_px * inst.nm_per_px
    inst["bbox_size_px"] = np.sqrt(inst.bbox_w_px * inst.bbox_h_px)
    inst["bbox_size_nm"] = inst.bbox_size_px * inst.nm_per_px
    inst["overlaps_other"] = inst.overlap_px > 0
    inst["hidden"] = inst.visible_px == 0

    # ---- near duplicates
    names = list(images.image)
    ncc = ncc_matrix([imgs[n] for n in names])
    ex_dup = images.groupby("bytes_md5").image.transform("count") > 1
    pairs = [(names[i], names[j], float(ncc[i, j])) for i, j in itertools.combinations(range(len(names)), 2) if ncc[i, j] > 0.3]
    pd.DataFrame(pairs, columns=["image_a", "image_b", "ncc"]).sort_values("ncc", ascending=False).to_parquet(out / "neardup_pairs.parquet")
    pub = images.published_split.to_numpy()
    tr_idx, te_idx = np.flatnonzero(pub == "train"), np.flatnonzero(pub == "val")
    images["max_ncc_to_train"] = [float(max(ncc[i, j] for j in tr_idx if j != i)) for i in range(len(names))]
    images["nearest_train"] = [names[max((j for j in tr_idx if j != i), key=lambda j: ncc[i, j])] for i in range(len(names))]
    images["exact_duplicate"] = ex_dup.to_numpy()

    # ---- splits
    rng = np.random.default_rng(SEED)
    test = sorted(images.image[te_idx])
    leak = set(images.image[te_idx][images.max_ncc_to_train[te_idx] > NEARDUP_NCC])
    test_clean = [t for t in test if t not in leak]
    pool = list(tr_idx)
    edges = [(a, b) for a, b in itertools.combinations(pool, 2) if ncc[a, b] > NEARDUP_NCC or raw_hash[names[a]] == raw_hash[names[b]]]
    cl = _clusters(len(names), edges)
    cl = [c for c in cl if c[0] in set(pool)]
    # quotas per group by largest remainder on the images, then clusters in random order while they fit
    gcount = images.iloc[pool].group.value_counts()
    raw_q = gcount * VAL_N / len(pool)
    quota = raw_q.astype(int)
    for g in (raw_q - quota).sort_values(ascending=False).index[: VAL_N - int(quota.sum())]:
        quota[g] += 1
    val, used = [], pd.Series(0, index=gcount.index)
    for k in rng.permutation(len(cl)):
        c = cl[k]
        gs = images.group.iloc[c].value_counts()
        if len(val) + len(c) <= VAL_N and all(used[g] + n <= quota[g] for g, n in gs.items()):
            val += c
            for g, n in gs.items():
                used[g] += n
    val = sorted(val)
    train = [i for i in pool if i not in set(val)]
    order = [train[i] for i in rng.permutation(len(train))]
    splits = {
        "variant": VARIANT, "seed": SEED, "rule": (
            "test = the 22 images in Jacobs et al.'s val folder (their Table 2 test set), identical in all three initial-split variants; "
            f"test_clean = test without images whose max shift-correlation to a training image exceeds {NEARDUP_NCC} ({len(leak)} images); "
            f"val = {VAL_N} of the 160 published training images, group-stratified, whole near-duplicate clusters only; train = the other {len(train)}; "
            "train_N = first N of one seeded permutation of train (nested)."),
        "test": test, "test_clean": test_clean, "val": sorted(names[i] for i in val), "train": sorted(names[i] for i in train),
        **{f"train_{n}": sorted(names[i] for i in order[:n]) for n in LEARNING_CURVE},
    }
    where = {n: "test" for n in test} | {names[i]: "val" for i in val} | {names[i]: "train" for i in train}
    images["split"] = images.image.map(where)
    images["test_leak"] = images.image.isin(leak)
    for n in LEARNING_CURVE:
        images[f"in_train_{n}"] = images.image.isin(splits[f"train_{n}"])
    inst = inst.merge(images[["image", "split", "group"]], on="image")

    # ---- components: connected components of the union mask, GT instances inside, watershed pieces
    label_cache = {}                       # rasterized polygons, built once per image (int16: fewer than 32k instances per image)

    def comps_for(fn, h, mp):
        if fn not in label_cache:
            a = inst[inst.image == fn]
            labels, _, _ = ins.rasterize_instances([np.array(json.loads(s)) for s in a.polygon], imgs[fn].shape)
            label_cache[fn] = labels.astype(np.int16)
        labels = label_cache[fn]
        ws, comps = ins.split_touching(labels > 0, h=h, min_piece_px=mp)
        return labels, ws, comps

    def score(files, h, mp):
        tot = {0.5: np.zeros(3, int), 0.75: np.zeros(3, int)}
        for fn in files:
            labels, ws, _ = comps_for(fn, h, mp)
            for thr in tot:
                r = ins.match_f1(ws, labels, thr)
                tot[thr] += [r["tp"], r["fp"], r["fn"]]
        return {thr: 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1) for thr, t in tot.items()}

    train_files = splits["train"]
    grid = []
    for h, mp in itertools.product(WS_GRID["h"], WS_GRID["min_piece_px"]):
        f = score(train_files, h, mp)
        grid.append({"h": h, "min_piece_px": mp, "f1_50_train": f[0.5], "f1_75_train": f[0.75]})
        print(f"  watershed h={h} min_piece={mp}: train F1@0.5 {f[0.5]:.4f} @0.75 {f[0.75]:.4f}", flush=True)
    base = score(train_files, 1e9, 1)
    print(f"  no watershed (components only): train F1@0.5 {base[0.5]:.4f} @0.75 {base[0.75]:.4f}")
    best = max(grid, key=lambda r: r["f1_50_train"])
    h, mp = best["h"], best["min_piece_px"]

    comp_rows = []
    for fn in images.image:
        labels, ws, comps = comps_for(fn, h, mp)
        a = inst[inst.image == fn]
        n_gt = a[~a.hidden].groupby("comp").size()
        for c in comps:
            comp_rows.append({"image": fn, "comp": c["comp"], "area_px": c["area"], "n_gt": int(n_gt.get(c["comp"], 0)), "n_ws": c["n_pieces"]})
    components = pd.DataFrame(comp_rows).merge(images[["image", "split"]], on="image")

    res = {}
    for name, files in (("train", splits["train"]), ("val", splits["val"]), ("test", splits["test"])):
        res[name] = {"watershed": score(files, h, mp), "components_only": score(files, 1e9, 1)}

    images.to_parquet(out / "images.parquet")
    inst.to_parquet(out / "instances.parquet")
    components.to_parquet(out / "components.parquet")
    (io.REPO_ROOT / "data/processed/p0").mkdir(parents=True, exist_ok=True)
    sp = io.REPO_ROOT / "data/processed/p0/splits.json"
    sp.write_text(json.dumps(splits, indent=1))

    c = components
    summary = {
        "n_images": len(images), "image_sizes": {f"{h_}x{w_}": int(n) for (h_, w_), n in images.groupby(["h", "w"]).size().items()},
        "n_by_split": images.split.value_counts().to_dict(),
        "n_instances": len(inst), "n_by_class": inst.cls.value_counts().to_dict(),
        "instances_by_split": inst.groupby("split").size().to_dict(),
        "instances_by_split_class": {f"{s}/{k}": int(v) for (s, k), v in inst.groupby(["split", "cls"]).size().items()},
        "vertices_72_or_73_frac": float(inst.n_vertices.isin([72, 73]).mean()),
        "outside_image_instances": int(inst.outside_image.sum()),
        "overlapping_instances": int(inst.overlaps_other.sum()), "hidden_instances": int(inst.hidden.sum()),
        "n_components": len(c), "components_with_gt_gt1": int((c.n_gt > 1).sum()),
        "gt_instances_in_multi_components": int(c[c.n_gt > 1].n_gt.sum()),
        "components_watershed_split": int((c.n_ws > 1).sum()),
        "components_by_split": {s: {"n": int(len(g)), "gt_multi": int((g.n_gt > 1).sum()), "ws_split": int((g.n_ws > 1).sum())} for s, g in c.groupby("split")},
        "watershed_grid_train": grid, "watershed_chosen": best, "components_only_train": base,
        "instance_recovery_vs_polygons": res,
        "exact_duplicate_images": int(images.exact_duplicate.sum()),
        "test_images_with_ncc_gt_threshold": sorted(leak),
        "test_max_ncc": images.set_index("image").max_ncc_to_train[test].round(3).to_dict(),
        "groups": {g: {s: int(n) for s, n in d.items()} for g, d in images.groupby("group").split.value_counts().unstack(fill_value=0).iterrows()},
        "splits": {k: len(v) for k, v in splits.items() if isinstance(v, list)},
    }
    # instances that live in a component with more than one GT instance, by class
    key = inst.merge(components[["image", "comp", "n_gt"]], on=["image", "comp"], how="left")
    summary["instances_in_multi_components_by_class"] = {k: int(v) for k, v in key[key.n_gt > 1].cls.value_counts().items()}
    summary["instances_in_multi_components_frac"] = float((key.n_gt > 1).mean())
    return summary, [sp, out / "images.parquet"]


# ---------------------------------------------------------------- Shen

def _fill_margins(g: np.ndarray, frac: float = 0.95) -> dict:
    """Width/height in px of the outer rows/columns that are at least `frac` pure white (>= 250) or pure black (<= 8).

    The authors registered whole screenshots, so drift leaves fill bands of one of these two colors at the edges (and the
    acquisition overlay moves with the content). A heuristic: the bottom band can also include the white info bar.
    """
    fill = (g >= 250) | (g <= 8)
    col, row = fill.mean(0) >= frac, fill.mean(1) >= frac

    def run(a):
        k = 0
        while k < len(a) and a[k]:
            k += 1
        return k

    return {"fill_l": run(col), "fill_r": run(col[::-1]), "fill_t": run(row), "fill_b": run(row[::-1])}


def shen(cfg: dict, out: Path) -> tuple[dict, list]:
    root = io.REPO_ROOT / SHEN["root"]
    H, W = SHEN["shape"]
    nm = 1.0 / SHEN["px_per_nm"]
    rows, frames = [], []
    train_list = {}
    for line in (root / "TRAIN/train.txt").read_text().splitlines():
        f, *bx = line.split()
        train_list[int(re.search(r"Frame(\d+)\.jpg", f).group(1))] = bx
    test_list = {int(p.stem[5:]): p.read_text().split() for p in sorted((root / "TEST").glob("Frame*.txt"))}
    for split, d in (("test", test_list), ("train", train_list)):
        for fr, bx in sorted(d.items()):
            img_path = root / ("TEST" if split == "test" else "TRAIN") / f"Frame{fr}.jpg"
            present = img_path.exists()
            mean, mg = None, dict.fromkeys(("fill_l", "fill_r", "fill_t", "fill_b"))
            if present:
                im = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
                assert im.shape == (H, W, 3) and (im[..., 0] == im[..., 1]).all() and (im[..., 1] == im[..., 2]).all()
                mean = float(im[..., 0].mean())
                mg = _fill_margins(im[..., 0])
            for j, t in enumerate(bx):
                x0, y0, x1, y1, c = map(int, t.split(","))
                rows.append({"frame": fr, "split": split, "box": j, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "cls": c})
            frames.append({"frame": fr, "split": split, "n_boxes": len(bx), "image_present": present, "mean_gl": mean,
                           "dpa": SHEN["dpa0"] + SHEN["dpa_per_frame"] * fr, **mg})
    boxes = pd.DataFrame(rows)
    boxes["w_px"], boxes["h_px"] = boxes.x1 - boxes.x0, boxes.y1 - boxes.y0
    boxes["size_px"] = np.sqrt(boxes.w_px * boxes.h_px)
    boxes["size_nm"] = boxes.size_px * nm
    boxes["touches_edge"] = (boxes.x0 <= 0) | (boxes.y0 <= 0) | (boxes.x1 >= W) | (boxes.y1 >= H)
    boxes["inverted"] = (boxes.w_px <= 0) | (boxes.h_px <= 0)
    fr = pd.DataFrame(frames)
    boxes.to_parquet(out / "boxes.parquet")
    fr.to_parquet(out / "frames.parquet")
    summary = {
        "frame_size_hw": [H, W], "nm_per_px": nm, "n_test_frames": int((fr.split == "test").sum()), "n_train_frames": int((fr.split == "train").sum()),
        "train_frames_listed_in_train_txt": sorted(train_list), "train_frames_with_image": sorted(fr[(fr.split == "train") & fr.image_present].frame.astype(int)),
        "test_frames": sorted(test_list), "boxes_by_split": boxes.groupby("split").size().to_dict(),
        "boxes_per_frame": {int(r.frame): int(r.n_boxes) for r in fr.itertuples()},
        "classes": sorted(boxes.cls.unique().tolist()), "boxes_touching_edge": int(boxes.touches_edge.sum()), "boxes_degenerate": int(boxes.inverted.sum()),
        "box_size_px_pctiles_5_50_95": np.percentile(boxes.size_px, [5, 50, 95]).round(1).tolist(),
        "box_size_nm_pctiles_5_50_95": np.percentile(boxes.size_nm, [5, 50, 95]).round(2).tolist(),
        "max_x1": int(boxes.x1.max()), "max_y1": int(boxes.y1.max()),
        "fill_margin_px_max": {k: int(fr[k].max()) for k in ("fill_l", "fill_r", "fill_t", "fill_b")},
    }
    return summary, [root / "TEST", root / "TRAIN" / "train.txt"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("which", nargs="?", default="both", choices=["both", "fecral", "shen"])
    a = ap.parse_args()
    cfg = io.load_config()
    for name, fn in (("fecral", fecral), ("shen", shen)):
        if a.which in ("both", name):
            out = io.data_dir(cfg, "interim", "p0", name)
            out.mkdir(parents=True, exist_ok=True)
            print(f"== {name}", flush=True)
            summary, inputs = fn(cfg, out)
            sj = out / "summary.json"
            sj.write_text(json.dumps(summary, indent=1, default=io._jsonable))
            for f in (out / "images.parquet", out / "instances.parquet", out / "components.parquet", out / "boxes.parquet", out / "frames.parquet", sj):
                if f.exists():
                    io.write_sidecar(f, {"p0_prepare": name, "seed": SEED, "val_n": VAL_N, "neardup_ncc": NEARDUP_NCC, "ws_grid": WS_GRID,
                                         "variant": VARIANT if name == "fecral" else None}, inputs)
            print(json.dumps({k: v for k, v in summary.items() if not isinstance(v, (list, dict)) or k in ("splits", "n_by_split", "n_by_class")}, indent=1, default=io._jsonable))
