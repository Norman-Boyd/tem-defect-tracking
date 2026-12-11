"""Correction program (STABILITY_PLAN.md, step 7): walk through the review list one item at a time and answer each one.

    python scripts/correct.py [path/to/review_list.csv] [--reviewer NAME]

With no path it opens data/poc/<id>/stability/review/review_list.csv of the default config. It asks for your name once, opens at the
first item without an answer, and saves every answer the moment you give it, so you can quit (Q or close the window) and come back.

The window shows a zoomed crop of one frame. The outline to judge is orange (this is the layer you can paint on). Thin white outlines
are the other detections of the same frame and blue ones are the stricter detector's, both for reference only. Keys:

    A  the outline is correct                    D  not a defect (noise, artifact)           U  can't tell
    E  edit: paint the right outline (X switches between paint and erase, [ ] change the brush size), then Enter
    S  it is really two or more defects: paint each with its own label (N picks the next label), then Enter
    M  a defect is missing nearby: paint it with a new label (N picks another), then Enter
    ,  .  look at the frame before / after (the outlines stay those of the judged frame)
    Esc  while painting: undo my painting and start over     Backspace  go back one item and answer it again     Q  quit

The score, the measures and the random flag of an item are never read by this program, so they cannot bias an answer.

Writes, next to review_list.csv (never touching it):
  answers.csv         append-only, one row per answer: item_id, action, timestamp (UTC), seconds on the item, reviewer, mask_path,
                      list_hash. Going back adds a row; the latest row per item is the answer. `list_hash` identifies the review list
                      the answer belongs to (a hash of its item columns; answers of another list are ignored, so item numbers
                      cannot get mixed up).
  masks/item_NNNN_k.npz   for edit / split / add: `mask` (uint16, the crop; 0 = background; edit: label 1 = the corrected outline;
                      split: one label per defect; add: label 1 = the original outline as left, labels >= 2 = the new defects),
                      with the crop offset in ROI and full-frame pixels so it maps back (`to_full_frame`).
Each file has a .json sidecar (git commit, python, inputs).

To send the answers back there is one file: results_<name>.zip, in the same folder. It is rewritten when you quit and when the last
item is answered (so it is always the whole set so far; a half-finished review can be sent too and finished later). It holds this
reviewer's rows of answers.csv, the masks they point to and a manifest.json (reviewer, list_hash, counts, whether it is complete).
It never holds the review list, so it carries no scores. scripts/import_answers.py checks and unpacks it on the receiving side.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from defects import io

ACTIONS = {"a": "accept", "d": "delete", "e": "edit", "s": "split", "m": "add", "u": "unsure"}
PAINT_ACTIONS = ("edit", "split", "add")                       # these need a painted mask
ITEM_COLUMNS = ["item_id", "frame", "source_frame", "label", "crop_y0_roi", "crop_x0_roi", "crop_y0_full", "crop_x0_full", "crop_size"]
ANSWER_COLUMNS = ["item_id", "action", "timestamp", "seconds", "reviewer", "mask_path", "list_hash"]
RESULTS_FORMAT = "defect-review-results/1"             # the `format` field of the manifest in results_<name>.zip

ORANGE, WHITE, BLUE = "#ff7a2e", "#f4f4f4", "#2f8cff"          # the outline being judged, the other detections, the stricter detector
PAINT = [ORANGE, "#3ddc84", "#e040fb", "#ffe14d", "#26c6da", "#ff5252", "#9ccc65", "#ab47bc", "#ffa726", "#5c6bc0", "#8d6e63", "#78909c"]

KEY_LINE = ("A accept &nbsp; D not a defect &nbsp; E edit &nbsp; S split &nbsp; M add &nbsp; U unsure &nbsp;|&nbsp; "
            ", . other frames &nbsp; Backspace back &nbsp; Q quit")
HINTS = {
    "edit": "EDIT: paint the correct outline with the mouse. X switches between paint and erase, [ ] change the brush size. "
            "Enter saves, Esc starts over.",
    "split": "SPLIT: leave one defect orange and paint each other defect with its own label (N picks the next label). "
             "Enter saves, Esc starts over.",
    "add": "ADD: paint the missing defect with the new label (N picks another label for a second one). Enter saves, Esc starts over.",
}


# ---------------------------------------------------------------- the review list and the answers

def items_hash(items: pd.DataFrame) -> str:
    """Identity of a review list: a hash of its item columns, not of the file. The score, measures and random flag are not part of it,
    so the list with those columns removed (what the browser version ships) has the same identity as the full one."""
    return hashlib.sha1(items[ITEM_COLUMNS].to_csv(index=False, lineterminator="\n").encode()).hexdigest()[:12]


def list_hash(path) -> str:
    return items_hash(load_items(path))


def load_items(path) -> pd.DataFrame:
    """Only the columns needed to show an item, in the order of the list. The score, the measures and the random flag are never
    read, so nothing in this program can show them."""
    try:
        items = pd.read_csv(path, usecols=ITEM_COLUMNS)
    except ValueError as err:
        raise SystemExit(f"{path} is not a review list written by run_stability.py ({err})") from err
    if items["item_id"].duplicated().any():
        raise SystemExit(f"{path}: item_id is not unique")
    return items[ITEM_COLUMNS].reset_index(drop=True)


def read_answers(path, lhash: str) -> tuple[pd.DataFrame, int]:
    """(every answer row that belongs to this review list, in file order; the number of rows that belong to another list)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=ANSWER_COLUMNS), 0
    rows = pd.read_csv(path, dtype={"mask_path": str, "list_hash": str, "reviewer": str}, keep_default_na=False)
    if list(rows.columns) != ANSWER_COLUMNS:
        raise SystemExit(f"{path} has unexpected columns {list(rows.columns)}; expected {ANSWER_COLUMNS}")
    mine = rows["list_hash"] == lhash
    return rows[mine].reset_index(drop=True), int((~mine).sum())


def latest(rows: pd.DataFrame) -> dict[int, str]:
    """{item_id: action}: the last row of each item wins."""
    return {int(i): a for i, a in zip(rows["item_id"], rows["action"])}


def first_unanswered(items: pd.DataFrame, answered) -> int:
    for pos, item_id in enumerate(items["item_id"]):
        if int(item_id) not in answered:
            return pos
    return len(items)


def append_answer(path, row: dict) -> None:
    """Append one row and force it to disk before returning (the answer is saved when the key is pressed)."""
    path = Path(path)
    new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, ANSWER_COLUMNS)
        if new:
            w.writeheader()
        w.writerow({c: row.get(c, "") for c in ANSWER_COLUMNS})
        f.flush()
        os.fsync(f.fileno())


def slug(name: str) -> str:
    """The reviewer's name as part of a file name."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "reviewer"


# ---------------------------------------------------------------- the masks

def check_mask(action: str, mask: np.ndarray) -> str | None:
    """None if `mask` is a valid answer for `action`, else a one-line message for the reviewer."""
    used = np.unique(mask[mask > 0])
    if action == "edit" and len(used) == 0:
        return "Nothing is painted. If this is not a defect, press D."
    if action == "split" and len(used) < 2:
        return "Paint each defect with its own label (N picks the next label), then press Enter."
    if action == "add" and not (mask > 1).any():
        return "Paint the missing defect with the new label (not the orange one), then press Enter."
    return None


def save_mask(review_dir, row, action: str, mask: np.ndarray, reviewer: str, lhash: str) -> str:
    """Write the mask of one answer to masks/item_NNNN_k.npz (k counts the answers to the item, so an earlier one is never
    overwritten) and its sidecar. Returns the path relative to `review_dir`."""
    review_dir = Path(review_dir)
    (review_dir / "masks").mkdir(exist_ok=True)
    item_id, k = int(row["item_id"]), 1
    while (review_dir / "masks" / f"item_{item_id:04d}_{k}.npz").exists():
        k += 1
    rel = Path("masks") / f"item_{item_id:04d}_{k}.npz"
    meta = {c: int(row[c]) for c in ITEM_COLUMNS}
    tmp = review_dir / "masks" / f".item_{item_id:04d}_{k}.tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, mask=np.asarray(mask, np.uint16), action=action, list_hash=lhash, **meta)
    os.replace(tmp, review_dir / rel)
    io.write_sidecar(review_dir / rel, {"tool": "scripts/correct.py", "item_id": item_id, "action": action, "reviewer": reviewer,
                                        "list_hash": lhash}, [review_dir / "review_list.csv"])
    return rel.as_posix()


def to_full_frame(npz_path, shape) -> np.ndarray:
    """A saved mask pasted into an empty image of `shape` (height, width of the full frame) at its full-frame offset."""
    with np.load(npz_path) as z:
        mask, y0, x0 = z["mask"], int(z["crop_y0_full"]), int(z["crop_x0_full"])
    out = np.zeros(shape, np.uint16)
    out[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
    return out


# ---------------------------------------------------------------- the arrays behind the list

class Source:
    """The stabilized stack and the two label stacks of a stability run, read lazily (only crops are loaded)."""

    def __init__(self, list_path):
        list_path = Path(list_path)
        side = list_path.with_name(list_path.name + ".json")
        stab = list_path.parent.parent
        try:
            inputs = [p["path"] for p in json.loads(side.read_text())["inputs"]]
            stack_path = next(p for p in inputs if p.endswith("stack.zarr"))
            summary = json.loads((stab / "stability_summary.json").read_text())
        except (OSError, KeyError, StopIteration, json.JSONDecodeError) as err:
            raise SystemExit(f"cannot find the stack and the label stacks of {list_path}: {err}") from err
        self.stack = io.open_stack(io.REPO_ROOT / stack_path)
        lo, hi = summary["thresholds"]
        self.first = int(summary["source_frames"][0])          # source frame of index 0 in the label stacks
        self.lo = io.open_stack(stab / f"labels_k{lo:.1f}.zarr")
        self.hi = io.open_stack(stab / f"labels_k{hi:.1f}.zarr")

    def crop(self, row) -> dict:
        """The item's crop: `images` (frames t-1, t, t+1, None where the stack has none), `focal` (the outline to judge as label 1),
        `others` (the other lower-cutoff outlines of the frame, as labels), `ref` (the stricter cutoff's outlines), `limits`."""
        s, y0, x0, t = (int(row[c]) for c in ("crop_size", "crop_y0_roi", "crop_x0_roi", "frame"))
        n = self.stack.shape[0]
        images = [np.asarray(self.stack[u, y0:y0 + s, x0:x0 + s], np.float32) if 0 <= u < n else None for u in (t - 1, t, t + 1)]
        j = int(row["source_frame"]) - self.first
        lo = np.asarray(self.lo[j, y0:y0 + s, x0:x0 + s])
        ref = np.asarray(self.hi[j, y0:y0 + s, x0:x0 + s])
        focal = (lo == int(row["label"])).astype(np.uint16)
        if not focal.any():
            raise SystemExit(f"item {int(row['item_id'])}: label {int(row['label'])} is not in the crop of frame {t}; "
                             "the review list does not belong to these label stacks")
        others = np.where((lo > 0) & (lo != int(row["label"])), lo, 0).astype(np.uint32)
        stack3 = np.stack([im for im in images if im is not None])
        a, b = np.percentile(stack3, [0.5, 99.5])
        return {"images": images, "focal": focal, "others": others, "ref": ref.astype(np.uint32), "limits": (float(a), float(max(b, a + 1e-3)))}


# ---------------------------------------------------------------- the session (no window)

class Session:
    """Which item is shown, the answers so far and the clock. Everything the window does to the files goes through here."""

    def __init__(self, list_path, reviewer: str):
        self.list_path = Path(list_path)
        self.dir = self.list_path.parent
        self.answers_path = self.dir / "answers.csv"
        self.reviewer = reviewer
        self.lhash = list_hash(self.list_path)
        self.items = load_items(self.list_path)
        self.rows, self.other_list = read_answers(self.answers_path, self.lhash)
        self.answered = latest(self.rows)
        self.i = first_unanswered(self.items, self.answered)
        self.t0 = time.monotonic()

    def __len__(self):
        return len(self.items)

    @property
    def done(self) -> bool:
        return self.i >= len(self.items)

    @property
    def row(self):
        return self.items.iloc[self.i]

    def go(self, i: int) -> None:
        self.i = min(max(i, 0), len(self.items))
        self.t0 = time.monotonic()

    def record(self, action: str, mask: np.ndarray | None = None) -> dict:
        """Save the answer to the current item (mask first, then the row that points to it)."""
        if self.done:
            raise ValueError("no item is open")
        if action in PAINT_ACTIONS and mask is None:
            raise ValueError(f"{action} needs a mask")
        row = self.row
        new_file = not self.answers_path.exists() or self.answers_path.stat().st_size == 0
        mask_path = save_mask(self.dir, row, action, mask, self.reviewer, self.lhash) if action in PAINT_ACTIONS else ""
        out = {"item_id": int(row["item_id"]), "action": action, "timestamp": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
               "seconds": round(time.monotonic() - self.t0, 1), "reviewer": self.reviewer, "mask_path": mask_path, "list_hash": self.lhash}
        append_answer(self.answers_path, out)
        if new_file:
            io.write_sidecar(self.answers_path, {"tool": "scripts/correct.py", "list_hash": self.lhash, "note": "append-only; the sidecar "
                             "describes the first session, each mask has its own sidecar"}, [self.list_path])
        self.rows = pd.concat([self.rows, pd.DataFrame([out])], ignore_index=True)
        self.answered[out["item_id"]] = action
        return out

    @property
    def results_path(self) -> Path:
        return self.dir / f"results_{slug(self.reviewer)}.zip"

    def export(self) -> Path:
        """Write results_<name>.zip: this reviewer's rows for this review list, the masks they point to, and manifest.json.
        Built from answers.csv on disk, so it is always the whole set so far. Replaces the earlier file (written to a temporary
        name first, so a failure never leaves half a zip)."""
        rows, _ = read_answers(self.answers_path, self.lhash)
        rows = rows[rows["reviewer"] == self.reviewer].reset_index(drop=True)
        final = latest(rows)
        masks = sorted(set(rows["mask_path"]) - {""})
        have = [m for m in masks if (self.dir / m).exists()]
        try:
            git = io.git_state()
        except Exception:                                   # a copy of the program without the repository
            git = {}
        manifest = {"format": RESULTS_FORMAT, "reviewer": self.reviewer, "list_hash": self.lhash,
                    "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"), "n_items": len(self.items),
                    "n_answered": len(final), "complete": len(final) == len(self.items), "n_rows": len(rows),
                    "counts": {a: sum(1 for x in final.values() if x == a) for a in ACTIONS.values()},
                    "missing_masks": sorted(set(masks) - set(have)), "tool": "scripts/correct.py", "git": git}
        tmp = self.results_path.with_name(self.results_path.name + ".tmp")
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("manifest.json", json.dumps(manifest, indent=2))
            z.writestr("answers.csv", rows.to_csv(index=False, lineterminator="\n"))
            for m in have:
                z.write(self.dir / m, m)
        os.replace(tmp, self.results_path)
        return self.results_path

    def counts(self) -> dict:
        c = {a: 0 for a in ACTIONS.values()}
        for a in self.answered.values():
            c[a] = c.get(a, 0) + 1
        return c


# ---------------------------------------------------------------- the window

def _prepare_qt() -> None:
    """Same WSLg workarounds as draw_ignore.py (xcb platform, the env's xcb libraries, PyOpenGL on GLX)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("draw_ignore", io.REPO_ROOT / "scripts" / "draw_ignore.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod._prepare_qt()


class Window:
    """The napari window on a Session. `Window(session, source)` builds it; `napari.run()` starts it."""

    def __init__(self, sess: Session, source: Source, show: bool = True):
        import napari
        from napari.utils.colormaps import DirectLabelColormap
        from qtpy.QtWidgets import QLabel

        self.sess, self.source = sess, source
        self.mode = None            # None, or "edit" / "split" / "add" while painting
        self.peek = 0               # -1, 0, +1: which frame of the item is shown
        self.note = ""
        self.exported = None        # the results file, once every item is answered
        self.data = None
        self.viewer = v = napari.Viewer(title="correct", show=show)
        v.dims.ndisplay = 2
        blank = np.zeros((2, 2), np.uint16)
        self.image = v.add_image(np.zeros((2, 2), np.float32), name="frame", colormap="gray", interpolation2d="nearest")
        self.others = v.add_labels(blank.copy(), name="other outlines (reference)", opacity=0.55, colormap=DirectLabelColormap(
            color_dict={None: WHITE, 0: "transparent"}))
        self.ref = v.add_labels(blank.copy(), name="stricter detector (reference)", opacity=0.6, colormap=DirectLabelColormap(
            color_dict={None: BLUE, 0: "transparent"}))
        self.focal = v.add_labels(blank.copy(), name="outline to judge", opacity=1.0, colormap=DirectLabelColormap(
            color_dict={None: "#ffffff", 0: "transparent", **{i + 1: c for i, c in enumerate(PAINT)}}))
        for lay in (self.ref, self.others):
            lay.contour = 1
            lay.editable = False
        v.layers.selection.active = self.focal
        self._style_focal(painting=False)

        self.header = QLabel()
        self.header.setWordWrap(True)
        self.header.setMargin(6)
        self.header.setStyleSheet("font-size: 15px;")
        dock = v.window.add_dock_widget(self.header, area="top", name="item")
        try:
            dock.setTitleBarWidget(QLabel(""))                     # no title bar: the header is the title
            v.window._qt_viewer.dockLayerList.setVisible(False)    # three layers are all there is; nothing to manage
            v.window._qt_viewer.viewerButtons.setVisible(False)
        except Exception:                                          # cosmetic only; private napari attributes
            pass
        v.window.resize(1100, 950)

        def bind(key, fn):                                         # the editable layer's own keys (E, M, Enter, Esc, ...) win over
            v.bind_key(key, lambda _v: fn(), overwrite=True)       # the viewer's, so each key is bound on both
            self.focal.bind_key(key, lambda _l: fn(), overwrite=True)

        for key, action in ACTIONS.items():
            bind(key, (lambda a: lambda: self.press(a))(action))
        for key, fn in {"n": self.next_label, "Enter": self.finish, "Escape": self.restart, "Backspace": self.back, ",": lambda: self.look(-1),
                        ".": lambda: self.look(1), "q": v.close}.items():
            bind(key, fn)
        self.show_item()

    # ------------------------------------------------------------ what is on screen
    def _style_focal(self, painting: bool) -> None:
        f = self.focal
        f.contour = 0                                  # filled but see-through: the pixels under a small outline must stay visible
        f.opacity = 0.5 if painting else 0.4
        f.mode = "paint" if painting else "pan_zoom"
        if painting:
            f.brush_size = 3

    def say(self, text: str = "") -> None:
        self.note = text
        self.draw_header()

    def draw_header(self) -> None:
        s = self.sess
        if s.done:
            c = s.counts()
            send = f"Please send this file back: <b>{self.exported}</b>" if self.exported else self.note
            self.header.setText(f"<b>All {len(s)} items are answered. Thank you.</b> &nbsp; Backspace goes back to change an answer, Q quits."
                                f"<br>{', '.join(f'{k} {n}' for k, n in c.items() if n)}. {send}")
            return
        before = s.answered.get(int(s.row["item_id"]))
        line2 = self.note or (HINTS[self.mode] if self.mode else "")
        if not line2 and before:
            line2 = f"You answered this one before: {before}. Press a key to change it."
        look = {-1: "showing the frame BEFORE", 0: "", 1: "showing the frame AFTER"}[self.peek]
        if look:
            line2 = f"<i>{look}; the outlines are those of the judged frame.</i> &nbsp; {line2}"
        self.header.setText(f"<b>Item {s.i + 1} / {len(s)}</b> &nbsp;|&nbsp; {KEY_LINE}<br>{line2 or '&nbsp;'}")
        self.viewer.title = f"correct: item {s.i + 1} / {len(s)}"

    def show_item(self) -> None:
        s = self.sess
        self.mode, self.peek, self.note = None, 0, ""
        for lay in (self.image, self.ref, self.others, self.focal):
            lay.visible = not s.done
        if s.done:
            self.data, self.exported = None, None
            try:
                self.exported = s.export()
            except OSError as err:
                self.note = f"The results file could not be written ({err}); your answers are safe in {s.answers_path}."
            self.draw_header()
            return
        self.data = d = self.source.crop(s.row)
        self.image.data = d["images"][1]
        self.image.contrast_limits = d["limits"]
        self.ref.data, self.others.data, self.focal.data = d["ref"], d["others"], d["focal"].copy()
        self._style_focal(painting=False)
        self.focal.selected_label = 1
        self.viewer.layers.selection.active = self.focal
        self.viewer.reset_view()
        self.draw_header()
        try:
            self.viewer.window._qt_viewer.canvas.native.setFocus()   # the keys go to the canvas
        except Exception:
            pass

    def look(self, step: int) -> None:
        """, and . : the frame before / after the judged one (the image only; the outlines stay)."""
        if self.sess.done:
            return
        peek = min(max(self.peek + step, -1), 1)
        if self.data["images"][1 + peek] is None:
            self.say("There is no frame there (the start or end of the video).")
            return
        self.peek, self.note = peek, ""
        self.image.data = self.data["images"][1 + peek]
        self.draw_header()

    # ------------------------------------------------------------ answers
    def press(self, action: str) -> None:
        if self.sess.done:
            return
        if action in PAINT_ACTIONS:
            self.start_painting(action)
        else:
            self.answer(action)

    def answer(self, action: str, mask=None) -> None:
        self.sess.record(action, mask)
        self.sess.go(self.sess.i + 1)
        self.show_item()

    def back(self) -> None:
        self.sess.go(self.sess.i - 1)
        self.show_item()

    def start_painting(self, action: str) -> None:
        if self.peek:
            self.peek = 0
            self.image.data = self.data["images"][1]
        if action == self.mode:
            return
        if self.mode is None:
            self._style_focal(painting=True)
        self.mode, self.note = action, ""
        self.focal.mode = "paint"
        used, sel = int(np.max(self.focal.data)), int(self.focal.selected_label)
        # edit repaints the outline itself (label 1); split and add paint with a label that is not in use yet
        self.focal.selected_label = 1 if action == "edit" else sel if sel >= 2 and sel > used else max(used, 1) + 1
        self.draw_header()

    def next_label(self) -> None:
        if self.mode is None:
            return
        used = int(np.max(self.focal.data))
        if int(self.focal.selected_label) <= used:                # the current label is in use: move to a fresh one
            self.focal.selected_label = used + 1

    def finish(self) -> None:
        """Enter: save the painting as the answer."""
        if self.mode is None or self.sess.done:
            return
        mask = np.asarray(self.focal.data).astype(np.uint16)
        problem = check_mask(self.mode, mask)
        if problem:
            self.say(problem)
            return
        self.answer(self.mode, mask)

    def restart(self) -> None:
        """Esc: throw the painting away and show the item as it was."""
        if self.mode is not None:
            self.show_item()


# ---------------------------------------------------------------- start-up

def tell(text: str) -> None:
    """A small message window after the review window has closed (the terminal may not be in view). Never fatal."""
    try:
        from qtpy.QtWidgets import QMessageBox

        QMessageBox.information(None, "Your answers are saved", text)
    except Exception:
        pass


def ask_reviewer(default: str) -> str:
    if not sys.stdin.isatty():
        raise SystemExit("not a terminal: give your name with --reviewer NAME")
    while True:
        name = input(f"Your name{f' [{default}]' if default else ''}: ").strip() or default
        if name:
            return name


def default_list(config="configs/poc.yaml") -> Path:
    from defects.poc import common

    return common.stage_dir(common.load_config(io.REPO_ROOT / config), "S0").parent / "stability" / "review" / "review_list.csv"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("review_list", nargs="?", type=Path, help="review_list.csv (default: the one of the default config)")
    ap.add_argument("--reviewer", help="your name (asked once at start-up if not given)")
    args = ap.parse_args()

    path = args.review_list or default_list()
    if not path.exists():
        raise SystemExit(f"{path} does not exist; run scripts/run_stability.py first")
    lhash = list_hash(path)
    rows, other = read_answers(path.parent / "answers.csv", lhash)
    reviewer = args.reviewer or ask_reviewer(str(rows["reviewer"].iloc[-1]) if len(rows) else "")
    sess = Session(path, reviewer)
    source = Source(path)
    if other:
        print(f"note: answers.csv also holds {other} rows for a different review list; they are ignored")
    print(f"{len(sess)} items, {len(sess.answered)} answered; starting at item {min(sess.i + 1, len(sess))}")

    _prepare_qt()
    import napari

    Window(sess, source)
    napari.run()

    c = sess.counts()
    secs = sess.rows.groupby("item_id")["seconds"].last() if len(sess.rows) else pd.Series(dtype=float)
    print(f"\n{len(sess.answered)} of {len(sess)} items answered: " + ", ".join(f"{k} {n}" for k, n in c.items() if n))
    if len(secs):
        print(f"median time per item {secs.median():.0f} s; answers are in {sess.answers_path}")
    if sess.answered:
        try:
            out = sess.export()
        except OSError as err:
            print(f"could not write the results file: {err}")
        else:
            print(f"\nPlease send this file back: {out}")
            tell(f"{len(sess.answered)} of {len(sess)} items answered.\n\nPlease send this file back:\n{out}")


if __name__ == "__main__":
    main()
