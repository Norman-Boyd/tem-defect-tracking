"""Instance outlines for labeled stills: polygons -> label images, and semantic mask -> instances.

Used by P0 (POC_PLAN.md) on the FeCrAl STEM set, whose expert labels are COCO polygons (one per defect), and
reusable for any mask-only labels (for example corrected video frames) that have no instance ids.

Two routes to instances, so they can be checked against each other where both exist:
  * `rasterize_instances`: the labelers' own polygons, drawn into one label image.
  * `split_touching`: the plan's route, connected components of the union mask plus a distance-transform watershed
    for touching defects. Marker rule is h-maxima of the Euclidean distance transform (a peak counts only if it
    rises at least `h` px above the saddle that joins it to a higher peak), the usual way to avoid splitting on
    pixel noise. Not from a specific paper; h and the minimum piece area are tuned on training images (see
    scripts/p0_prepare.py).
"""

import numpy as np
from scipy import ndimage as ndi
from skimage.draw import polygon
from skimage.morphology import local_maxima, reconstruction
from skimage.segmentation import watershed


def polygon_area(p: np.ndarray) -> float:
    """Shoelace area of a polygon given as (N, 2) x,y vertices."""
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def polygon_mask(poly: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of one polygon (N, 2) x,y, clipped to `shape` (H, W).

    Coordinates follow the COCO / VIA convention: continuous, pixel (r, c) covers [c, c+1) x [r, r+1), so its center
    is (c + 0.5, r + 0.5). A pixel is inside when its center is. (cv2.fillPoly also paints the boundary pixels,
    which inflates a 5 px dot's area by about half; it is not used here for that reason.)
    """
    p = np.asarray(poly, np.float64)
    m = np.zeros(shape, bool)
    rr, cc = polygon(p[:, 1] - 0.5, p[:, 0] - 0.5, shape)
    m[rr, cc] = True
    return m


def rasterize_instances(polys: list[np.ndarray], shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray, dict]:
    """Draw polygons into a label image; instance i gets label i + 1, background 0.

    Where polygons overlap, the smaller one wins, so a black dot sitting on a loop is not erased. Returns
    (labels int32, n_cover uint8, stats): n_cover counts how many polygons cover each pixel (saturating at 255), so
    the pixels that lost an overlap are the ones with n_cover > 1. stats has per-instance arrays `area_px` (own
    mask, clipped to the image), `overlap_px` (own pixels also covered by another polygon) and `visible_px` (pixels
    left in the label image; 0 means the instance is entirely hidden under smaller ones).
    """
    labels = np.zeros(shape, np.int32)
    cover = np.zeros(shape, np.uint8)
    masks = [polygon_mask(p, shape) for p in polys]
    area = np.array([int(m.sum()) for m in masks], np.int64)
    for i in np.argsort(-area, kind="stable"):                        # large first, small drawn last (on top)
        labels[masks[i]] = i + 1
        cover[masks[i]] = np.minimum(cover[masks[i]], 254) + 1
    overlap = np.array([int((cover[m] > 1).sum()) for m in masks], np.int64)
    visible = np.bincount(labels.ravel(), minlength=len(polys) + 1)[1:]
    return labels, cover, {"area_px": area, "overlap_px": overlap, "visible_px": visible}


def split_touching(mask: np.ndarray, h: float = 1.0, min_piece_px: int = 4, connectivity: int = 2):
    """Connected components of a boolean `mask`, then a distance-transform watershed inside each component.

    A component is split only where the distance transform has two or more maxima separated by a saddle at least
    `h` px below the lower of them (see `_h_markers`). Pieces smaller than `min_piece_px` are merged back into the neighbour they
    share the longest border with (if none, they are kept). Returns (labels int32, comps) with comps a list of dicts
    {comp, area, n_pieces} in component-label order; labels are 1..K, unique over the image.
    """
    cc, n = ndi.label(mask, structure=ndi.generate_binary_structure(2, connectivity))
    out = np.zeros(mask.shape, np.int32)
    comps, nxt = [], 1
    objs = ndi.find_objects(cc)
    for c, sl in enumerate(objs, start=1):
        sl = tuple(slice(max(s.start - 1, 0), s.stop + 1) for s in sl)       # 1 px margin so the edt sees the true border
        m = cc[sl] == c
        pad = np.pad(m, 1)                                                    # edt treats the array edge as foreground otherwise
        edt = ndi.distance_transform_edt(pad)[1:-1, 1:-1]
        mk, k = ndi.label(_h_markers(edt, h) & m, structure=np.ones((3, 3)))
        if k > 1:
            ws = watershed(-edt, mk, mask=m)
            ws = _merge_small(ws, min_piece_px)
        else:
            ws = m.astype(np.int32)
        ids = [i for i in np.unique(ws) if i > 0]
        for j, i in enumerate(ids):
            out[sl][ws == i] = nxt + j
        comps.append({"comp": c, "area": int(m.sum()), "n_pieces": len(ids)})
        nxt += len(ids)
    return out, comps


def _h_markers(edt: np.ndarray, h: float) -> np.ndarray:
    """One connected marker per h-maximum of `edt`: the regional maxima of the h-reconstruction.

    skimage's `h_maxima` returns every pixel at the top of an h-dome, so two pixels with exactly equal value on the
    same ridge (common for an elongated ellipse, whose distance-transform ridge is nearly flat) come back as two
    separate peaks and the ellipse is cut in two. The reconstruction `reconstruction(edt - h, edt)` fills such a
    ridge into one plateau, whose regional maximum is a single connected marker.
    """
    rec = reconstruction(edt - h, edt, method="dilation")
    return local_maxima(rec, connectivity=2)


def _merge_small(ws: np.ndarray, min_px: int) -> np.ndarray:
    """Merge watershed pieces below `min_px` into the neighbour they share the longest border with."""
    ws = ws.copy()
    changed = True
    while changed:
        changed = False
        ids, cnt = np.unique(ws[ws > 0], return_counts=True)
        if len(ids) < 2:
            break
        for i in ids[np.argsort(cnt)]:
            if (ws == i).sum() >= min_px:
                break                                                         # sorted ascending: the rest are big enough
            ring = ndi.binary_dilation(ws == i, structure=np.ones((3, 3))) & (ws != i) & (ws > 0)
            if not ring.any():
                continue
            nb, nc = np.unique(ws[ring], return_counts=True)
            ws[ws == i] = nb[np.argmax(nc)]
            changed = True
            break
    return ws


def iou_matrix(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """IoU between every label of label image `a` and every label of `b` (same shape; 0 is background).

    Returns (iou (na, nb), ids_a, ids_b) without the background row/column. Computed from the joint histogram, so
    the cost is the number of pixels, not na * nb mask comparisons.
    """
    ids_a, ids_b = np.union1d(np.unique(a), [0]), np.union1d(np.unique(b), [0])
    ia, ib = np.searchsorted(ids_a, a.ravel()), np.searchsorted(ids_b, b.ravel())
    joint = np.zeros((len(ids_a), len(ids_b)), np.int64)
    np.add.at(joint, (ia, ib), 1)
    union = joint.sum(1)[:, None] + joint.sum(0)[None, :] - joint
    iou = (joint / np.maximum(union, 1))[1:, 1:]
    return iou, ids_a[1:], ids_b[1:]


def match_f1(pred: np.ndarray, gt: np.ndarray, thr: float = 0.5) -> dict:
    """Instance precision / recall / F1 at IoU >= `thr` with one-to-one (Hungarian) matching of label images."""
    from scipy.optimize import linear_sum_assignment

    iou, ids_p, ids_g = iou_matrix(pred, gt)
    npred, ngt = len(ids_p), len(ids_g)
    if npred == 0 or ngt == 0:
        return {"tp": 0, "fp": npred, "fn": ngt, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    r, c = linear_sum_assignment(-iou)
    tp = int((iou[r, c] >= thr).sum())
    p, rc = tp / npred, tp / ngt
    return {"tp": tp, "fp": npred - tp, "fn": ngt - tp, "precision": p, "recall": rc,
            "f1": 0.0 if tp == 0 else 2 * p * rc / (p + rc)}
