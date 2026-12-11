"""Check and unpack the results file a reviewer sent back (results_<name>.zip from scripts/correct.py).

    python scripts/import_answers.py results_Jane.zip [--review-dir data/poc/<id>/stability/review]

It refuses a file that was made for a different review list (the manifest's `list_hash` must equal that of review_list.csv in
the review folder), that holds anything but manifest.json, answers.csv and masks/item_NNNN_k.npz, whose rows disagree with the
manifest, or that points to a mask it does not hold. The zip came from outside, so nothing is extracted by name: each allowed
file is read and written to a path built here.

The result goes to <review-dir>/returned/<name>_<time the reviewer made the file>/ (manifest.json, answers.csv, masks/), next to
the answers of everyone else and never over them. The latest row per item in answers.csv is that reviewer's answer. A second file
from the same reviewer (a finished review after a partial one) is a new folder; use the newest. The same file twice is recognised.
"""

from __future__ import annotations

import argparse
import importlib.util
import io as _io
import json
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from defects import io

spec = importlib.util.spec_from_file_location("correct", io.REPO_ROOT / "scripts" / "correct.py")
correct = importlib.util.module_from_spec(spec)
sys.modules.setdefault("correct", correct)
spec.loader.exec_module(correct)

MASK_NAME = re.compile(r"^masks/item_(\d{4,})_\d+\.(npz|npy)$")        # .npy: what the browser version writes (a bare 2-D array)
MAX_BYTES = 50_000_000                                  # a results file is under a megabyte; refuse something absurd


def _load_mask(blob: bytes) -> np.ndarray:
    """The mask array of a .npz (correct.py) or a .npy (browser) file, without ever unpickling."""
    loaded = np.load(_io.BytesIO(blob), allow_pickle=False)
    if isinstance(loaded, np.ndarray):
        return loaded
    with loaded as z:
        return z["mask"]


def default_review_dir() -> Path:
    return correct.default_list().parent


def read_zip(path: Path) -> tuple[dict, pd.DataFrame, dict[str, bytes]]:
    """(manifest, answers, {mask name: bytes}) of a results zip, with the checks that need no review list."""
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as err:
        raise SystemExit(f"{path} is not a readable zip file ({err})") from err
    with z:
        names = z.namelist()
        bad = [n for n in names if n not in ("manifest.json", "answers.csv") and not MASK_NAME.match(n)]
        if bad:
            raise SystemExit(f"{path} holds files that a results file never has: {bad[:3]}")
        if sum(i.file_size for i in z.infolist()) > MAX_BYTES:
            raise SystemExit(f"{path} is far larger than a results file should be")
        for need in ("manifest.json", "answers.csv"):
            if need not in names:
                raise SystemExit(f"{path} has no {need}")
        manifest = json.loads(z.read("manifest.json"))
        answers = pd.read_csv(_io.BytesIO(z.read("answers.csv")), dtype={"mask_path": str, "list_hash": str, "reviewer": str},
                              keep_default_na=False)
        masks = {n: z.read(n) for n in names if n.startswith("masks/")}
    if manifest.get("format") != correct.RESULTS_FORMAT:
        raise SystemExit(f"{path}: unknown format {manifest.get('format')!r} (expected {correct.RESULTS_FORMAT})")
    if list(answers.columns) != correct.ANSWER_COLUMNS:
        raise SystemExit(f"{path}: answers.csv has columns {list(answers.columns)}, expected {correct.ANSWER_COLUMNS}")
    return manifest, answers, masks


def import_results(zip_path, review_dir) -> dict:
    """Check `zip_path` against the review list in `review_dir` and unpack it. Returns what was done (for the printout)."""
    zip_path, review_dir = Path(zip_path), Path(review_dir)
    lst = review_dir / "review_list.csv"
    if not lst.exists():
        raise SystemExit(f"{lst} does not exist: pass --review-dir")
    manifest, answers, masks = read_zip(zip_path)
    mine = correct.list_hash(lst)
    if manifest.get("list_hash") != mine:
        raise SystemExit(f"{zip_path} was made for review list {manifest.get('list_hash')}, but {lst} is {mine}: not the same list")
    items = correct.load_items(lst)
    if not (answers["list_hash"] == mine).all() or not (answers["reviewer"] == manifest["reviewer"]).all():
        raise SystemExit(f"{zip_path}: answers.csv has rows that are not this reviewer's rows for this list")
    unknown = sorted(set(answers["item_id"]) - set(items["item_id"]))
    if unknown:
        raise SystemExit(f"{zip_path}: answers for items that are not in the review list: {unknown[:5]}")
    wanted = set(answers["mask_path"]) - {""}
    absent = sorted(wanted - set(masks))
    if absent:
        raise SystemExit(f"{zip_path}: answers point to masks that are not in the file: {absent[:3]}")
    size = items.set_index("item_id")["crop_size"]
    for name, blob in masks.items():                    # every mask must load as plain arrays (no pickles): a 2-D crop of the right size
        arr = _load_mask(blob)
        item = int(MASK_NAME.match(name).group(1))
        if item not in size.index or arr.ndim != 2 or arr.shape != (int(size[item]),) * 2 or arr.dtype.kind not in "ui":
            raise SystemExit(f"{zip_path}: {name} is not an integer mask of the right size for an item in the list")

    stamp = re.sub(r"[^0-9]", "", manifest["created_utc"])[:14]
    dest = review_dir / "returned" / f"{correct.slug(manifest['reviewer'])}_{stamp[:8]}-{stamp[8:]}"
    final = correct.latest(answers)
    info = {"dest": dest, "reviewer": manifest["reviewer"], "created_utc": manifest["created_utc"], "n_items": len(items),
            "n_answered": len(final), "complete": len(final) == len(items), "counts": manifest["counts"], "n_masks": len(wanted),
            "median_seconds": float(answers.groupby("item_id")["seconds"].last().median()) if len(answers) else None}
    if dest.exists():
        info["already_imported"] = True
        return info
    (dest / "masks").mkdir(parents=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2))
    by_item = items.set_index("item_id")
    converted = 0
    for name in sorted(wanted):
        if name.endswith(".npy"):                       # the browser writes a bare array; keep one form on disk (see correct.save_mask)
            first = answers[answers["mask_path"] == name].iloc[0]
            row = by_item.loc[int(first["item_id"])]
            meta = {c: int(row[c]) if c != "item_id" else int(first["item_id"]) for c in correct.ITEM_COLUMNS}
            out = _io.BytesIO()
            np.savez_compressed(out, mask=_load_mask(masks[name]).astype(np.uint16), action=first["action"], list_hash=mine, **meta)
            (dest / name).with_suffix(".npz").write_bytes(out.getvalue())
            answers.loc[answers["mask_path"] == name, "mask_path"] = name[:-4] + ".npz"
            converted += 1
        else:
            (dest / name).write_bytes(masks[name])
    answers.to_csv(dest / "answers.csv", index=False)
    info["already_imported"], info["converted_npy"] = False, converted
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="results_<name>.zip")
    ap.add_argument("--review-dir", type=Path, default=None, help="folder with review_list.csv (default: the one of the default config)")
    args = ap.parse_args()
    info = import_results(args.results, args.review_dir or default_review_dir())
    c = info["counts"]
    print(f"{'already imported' if info['already_imported'] else 'imported'}: {info['dest']}")
    print(f"reviewer {info['reviewer']}, file made {info['created_utc']}")
    print(f"{info['n_answered']} of {info['n_items']} items answered" + ("" if info["complete"] else " (not finished)")
          + ": " + ", ".join(f"{k} {n}" for k, n in c.items() if n) + f"; {info['n_masks']} masks")
    if info["median_seconds"] is not None:
        print(f"median time per item {info['median_seconds']:.0f} s")


if __name__ == "__main__":
    main()
