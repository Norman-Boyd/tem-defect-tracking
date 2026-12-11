"""Build the review tool as ONE html file that runs in any recent browser (Windows, Mac, Linux), with no install.

    python scripts/build_review_html.py [path/to/review_list.csv] [--out defect_review.html]

It is the napari tool of scripts/correct.py (same keys, same outlines, same answers) for someone who cannot run Python. The page holds
a "pack": for each item of the review list the three frames (before, at, after) as 8-bit crops, the orange outline to judge and the two
sets of reference outlines. Nothing else: no score, no measure, no random flag, no coordinates, no track number (the list's identity is
`correct.list_hash`, a hash of the item columns only, so it equals the full list's). The page template is scripts/review_tool.html.

The reviewer's answers stay in their browser (localStorage) and go back as one zip, results_<name>.zip, in the same format as
correct.py's, with the masks as bare .npy arrays; scripts/import_answers.py reads both.

Pack layout, per item, before zlib (little-endian, s = crop size, n = s*s): 4 header bytes (bit 0: a frame before exists, bit 1: a frame
after exists), 3 frames as uint8 (before, at, after; zeros where absent), the outline to judge as uint8 (0/1), the other lower-cutoff
outlines as uint16 labels (renumbered 1..k within the crop), the stricter cutoff's outlines the same way. Frames are scaled to 0..255
with the same limits correct.py shows (0.5 and 99.5 percentile of the three crops).
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import importlib.util
import json
import sys
import zlib
from pathlib import Path

import numpy as np

from defects import io

spec = importlib.util.spec_from_file_location("correct", io.REPO_ROOT / "scripts" / "correct.py")
correct = importlib.util.module_from_spec(spec)
sys.modules.setdefault("correct", correct)
spec.loader.exec_module(correct)

TEMPLATE = io.REPO_ROOT / "scripts" / "review_tool.html"
MARK = "/*__PACK__*/"
PACK_FORMAT = "defect-review-pack/1"


def _renumber(labels: np.ndarray) -> np.ndarray:
    """Instance labels of a crop as 1..k (0 stays 0), uint16."""
    out = np.zeros(labels.shape, np.uint16)
    ids = np.unique(labels[labels > 0])
    if len(ids) > 65535:
        raise ValueError("too many outlines in one crop")
    for new, old in enumerate(ids, 1):
        out[labels == old] = new
    return out


def pack_item(crop: dict) -> bytes:
    """One item of the pack, before zlib (layout in the module docstring)."""
    images, (lo, hi) = crop["images"], crop["limits"]
    s = crop["focal"].shape[0]
    frames = [np.zeros((s, s), np.uint8) if im is None else np.clip(np.rint((im - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8)
              for im in images]
    flags = (images[0] is not None) | ((images[2] is not None) << 1)
    return b"".join([bytes([flags, 0, 0, 0]), *(f.tobytes() for f in frames), crop["focal"].astype(np.uint8).tobytes(),
                     _renumber(crop["others"]).astype("<u2").tobytes(), _renumber(crop["ref"]).astype("<u2").tobytes()])


def unpack_item(blob: bytes, s: int) -> dict:
    """The inverse of `pack_item` (for the tests; the page does the same in JavaScript)."""
    n = s * s
    flags = blob[0]
    frames = [np.frombuffer(blob, np.uint8, n, 4 + k * n).reshape(s, s) for k in range(3)]
    return {"has": [bool(flags & 1), True, bool(flags & 2)], "frames": frames,
            "focal": np.frombuffer(blob, np.uint8, n, 4 + 3 * n).reshape(s, s),
            "others": np.frombuffer(blob, "<u2", n, 4 + 4 * n).reshape(s, s), "ref": np.frombuffer(blob, "<u2", n, 4 + 6 * n).reshape(s, s)}


def build_pack(list_path) -> dict:
    items = correct.load_items(list_path)
    if items["crop_size"].nunique() != 1:
        raise SystemExit("the items have different crop sizes")
    src = correct.Source(list_path)
    packed = []
    for _, row in items.iterrows():
        blob = zlib.compress(pack_item(src.crop(row)), 9)
        packed.append({"item_id": int(row["item_id"]), "blob": base64.b64encode(blob).decode("ascii")})
    try:
        commit = io.git_state().get("commit")
    except Exception:
        commit = None
    return {"format": PACK_FORMAT, "list_hash": correct.items_hash(items), "crop_size": int(items["crop_size"].iloc[0]),
            "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "git_commit": commit, "items": packed}


def build_html(list_path, out) -> Path:
    template = TEMPLATE.read_text(encoding="utf-8")
    if template.count(MARK) != 1:
        raise SystemExit(f"{TEMPLATE} must contain {MARK} exactly once")
    pack = json.dumps(build_pack(list_path), separators=(",", ":"))
    assert "</" not in pack
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace(MARK, pack), encoding="utf-8")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("review_list", nargs="?", type=Path, help="review_list.csv (default: the one of the default config)")
    ap.add_argument("--out", type=Path, help="the html file to write (default: defect_review.html next to the review list)")
    args = ap.parse_args()
    path = args.review_list or correct.default_list()
    out = build_html(path, args.out or path.parent / "defect_review.html")
    print(f"{out}  ({out.stat().st_size / 1e6:.1f} MB, list {correct.list_hash(path)}, {len(correct.load_items(path))} items)")


if __name__ == "__main__":
    main()
