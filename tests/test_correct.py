"""scripts/correct.py: the review list, the answer log, the masks and the crops (no window), then the window driven by key presses."""

import importlib.util
import json
import sys
import zipfile

import numpy as np
import pandas as pd
import pytest

from defects import io

spec = importlib.util.spec_from_file_location("correct", io.REPO_ROOT / "scripts" / "correct.py")
correct = importlib.util.module_from_spec(spec)
sys.modules["correct"] = correct
spec.loader.exec_module(correct)

spec2 = importlib.util.spec_from_file_location("import_answers", io.REPO_ROOT / "scripts" / "import_answers.py")
import_answers = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(import_answers)

SIZE, FIRST = 16, 10                         # crop side; source frame of index 0 in the label stacks


@pytest.fixture
def folder(tmp_path):
    """A stability folder in miniature: a 6-frame stack, 4 label frames (source frames 10-13, stack frames 2-5) at both cutoffs,
    a review list with the columns run_stability.py writes (score, measures, is_random included) and the files that point to them."""
    stab = tmp_path / "stability"
    (stab / "review").mkdir(parents=True)
    rng = np.random.default_rng(0)
    stack = rng.normal(100, 5, (6, 40, 40)).astype(np.float32)
    s = io.create_zarr(tmp_path / "S0_stabilize" / "stack.zarr", stack.shape, np.float32)
    for i in range(len(stack)):
        s[i] = stack[i]
    for k, shrink in ((1.5, 0), (2.0, 2)):
        z = io.create_zarr(stab / f"labels_k{k}.zarr", (4, 40, 40), np.uint32)
        for j in range(4):                                  # label ids differ by frame so a wrong frame index is caught
            im = np.zeros((40, 40), np.uint32)
            im[10 + shrink:20 - shrink, 10 + shrink:20 - shrink] = 7 + j            # the item's outline
            im[7:10, 5:9] = 50 + j                                                  # another detection, inside the crop (offset 6, 4)
            z[j] = im
    rows = []
    for item_id, (frame, label) in enumerate([(3, 8), (4, 9), (5, 10), (2, 7)], 1):    # frame = stack index; source frame = frame + 8
        rows.append({"item_id": item_id, "source_frame": frame + 8, "frame": frame, "label": label, "track_id": 99, "y_roi": 15.0, "x_roi": 15.0,
                     "y_full": 140.0, "x_full": 390.0, "crop_y0_full": 125 + 6, "crop_x0_full": 375 + 4, "crop_y0_roi": 6, "crop_x0_roi": 4,
                     "crop_size": SIZE, "score": 1.9, "missing": 1, "pieces": 0, "outline_change": 1.0, "best_iou": 0.0, "best_label": 0,
                     "area_ratio": np.nan, "contrast": 0.9, "depth": 1.6, "area": 100.0, "gb_dist": 12.0, "score_rank": 3, "is_random": item_id == 2})
    lst = stab / "review" / "review_list.csv"
    pd.DataFrame(rows).to_csv(lst, index=False)
    lst.with_name("review_list.csv.json").write_text(json.dumps({"inputs": [{"path": str(tmp_path / "S0_stabilize" / "stack.zarr")}]}))
    (stab / "stability_summary.json").write_text(json.dumps({"thresholds": [1.5, 2.0], "source_frames": [FIRST, FIRST + 4]}))
    return lst, stack


def test_items_carry_no_score_measure_or_random_flag(folder):
    lst, _ = folder
    items = correct.load_items(lst)
    assert list(items.columns) == correct.ITEM_COLUMNS
    assert not {"score", "missing", "pieces", "outline_change", "best_iou", "area_ratio", "contrast", "depth", "is_random",
                "score_rank", "track_id"} & set(items.columns)
    assert items["item_id"].tolist() == [1, 2, 3, 4]                              # the order of the list


def test_a_file_that_is_not_a_review_list_is_refused(tmp_path):
    bad = tmp_path / "x.csv"
    pd.DataFrame({"a": [1]}).to_csv(bad, index=False)
    with pytest.raises(SystemExit, match="not a review list"):
        correct.load_items(bad)


def test_crop_picks_the_right_frames_labels_and_outline(folder):
    lst, stack = folder
    src = correct.Source(lst)
    items = correct.load_items(lst)
    d = src.crop(items.iloc[0])                                                   # frame 3 = source frame 11 = label index 1
    np.testing.assert_array_equal(d["images"][1], stack[3, 6:6 + SIZE, 4:4 + SIZE])
    np.testing.assert_array_equal(d["images"][0], stack[2, 6:22, 4:20])
    np.testing.assert_array_equal(d["images"][2], stack[4, 6:22, 4:20])
    assert d["focal"].dtype == np.uint16 and set(np.unique(d["focal"])) == {0, 1}
    assert d["focal"].sum() == 100 and d["focal"][4:14, 6:16].all()                # the 10 x 10 outline at (10, 10) = (4, 6) in the crop
    assert set(np.unique(d["others"][d["others"] > 0])) == {51}                   # the other detection of label frame 1, not the outline itself
    assert (d["ref"][6:12, 8:14] == 8).all() and (d["ref"] == 51).sum() == 12     # the stricter cutoff's outline (shrunk by 2) and detection
    assert d["limits"][0] < d["limits"][1]
    end = src.crop(items.iloc[2])                                                 # frame 5 = the last stack frame: nothing after it
    assert end["images"][2] is None and end["images"][0] is not None


def test_crop_refuses_a_list_that_does_not_belong_to_the_labels(folder):
    lst, _ = folder
    df = pd.read_csv(lst)
    df.loc[0, "label"] = 999
    df.to_csv(lst, index=False)
    with pytest.raises(SystemExit, match="does not belong"):
        correct.Source(lst).crop(correct.load_items(lst).iloc[0])


def test_answers_are_saved_at_once_resume_and_the_latest_wins(folder):
    lst, _ = folder
    s = correct.Session(lst, "Ada")
    assert s.i == 0 and not s.answered
    s.record("accept"); s.go(1)
    s.record("delete"); s.go(2)
    again = correct.Session(lst, "Ada")                                           # a new start resumes at the first item without an answer
    assert again.i == 2 and again.answered == {1: "accept", 2: "delete"}
    again.go(0)                                                                   # back to item 1 and answer it again
    again.record("unsure")
    rows = pd.read_csv(lst.parent / "answers.csv", keep_default_na=False)
    assert list(rows.columns) == correct.ANSWER_COLUMNS
    assert rows["item_id"].tolist() == [1, 2, 1] and rows["action"].tolist() == ["accept", "delete", "unsure"]     # appended, never rewritten
    assert (rows["reviewer"] == "Ada").all() and (rows["seconds"] >= 0).all()
    assert correct.Session(lst, "Ada").answered == {1: "unsure", 2: "delete"}
    assert (lst.parent / "answers.csv.json").exists()
    # the first session ends at 3; once everything is answered the session is done and shows nothing to answer
    s3 = correct.Session(lst, "Ada")
    s3.record("accept"); s3.go(3); s3.record("accept"); s3.go(4)
    assert s3.done and correct.Session(lst, "Ada").done
    with pytest.raises(ValueError):
        s3.record("accept")


def test_answers_of_another_review_list_are_not_mixed_in(folder):
    lst, _ = folder
    s = correct.Session(lst, "Ada")
    s.record("accept")
    df = pd.read_csv(lst)
    df.loc[0, "crop_x0_roi"] += 1                                                 # a different list (an item moved) with the same item numbers
    df.to_csv(lst, index=False)
    other = correct.Session(lst, "Ada")
    assert other.i == 0 and other.answered == {} and other.other_list == 1


def test_paint_answers_need_a_valid_mask(folder):
    assert correct.check_mask("edit", np.zeros((4, 4), np.uint16))
    one = np.zeros((4, 4), np.uint16); one[1, 1] = 1
    two = one.copy(); two[2, 2] = 2
    assert correct.check_mask("edit", one) is None
    assert correct.check_mask("split", one) and correct.check_mask("split", two) is None
    assert correct.check_mask("add", one) and correct.check_mask("add", two) is None
    lst, _ = folder
    with pytest.raises(ValueError, match="needs a mask"):
        correct.Session(lst, "Ada").record("split")


def test_a_saved_mask_maps_back_to_the_full_frame_and_is_never_overwritten(folder):
    lst, _ = folder
    s = correct.Session(lst, "Ada")
    mask = np.zeros((SIZE, SIZE), np.uint16)
    mask[2:5, 3:6] = 1
    mask[8:10, 8:10] = 2
    out = s.record("split", mask)
    assert out["mask_path"] == "masks/item_0001_1.npz" and (lst.parent / "masks" / "item_0001_1.npz.json").exists()
    full = correct.to_full_frame(lst.parent / out["mask_path"], (1024, 1024))
    assert full.shape == (1024, 1024) and full.sum() == mask.sum()
    ys, xs = np.nonzero(full == 1)
    assert (ys.min(), xs.min()) == (125 + 6 + 2, 375 + 4 + 3)                      # crop offset (6, 4) in the ROI whose origin is (125, 375)
    s.go(0)
    second = s.record("split", mask)                                              # answering again writes a new file
    assert second["mask_path"] == "masks/item_0001_2.npz"
    with np.load(lst.parent / "masks" / "item_0001_1.npz") as z:
        assert z["action"] == "split" and int(z["crop_y0_roi"]) == 6 and int(z["frame"]) == 3 and int(z["source_frame"]) == 11
    side = json.loads((lst.parent / "masks" / "item_0001_1.npz.json").read_text())
    assert side["git"]["commit"] and side["config"]["item_id"] == 1


# ---------------------------------------------------------------- the window

@pytest.fixture
def window(folder, monkeypatch):
    pytest.importorskip("napari")
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    lst, _ = folder
    try:
        correct._prepare_qt()
        win = correct.Window(correct.Session(lst, "Ada"), correct.Source(lst), show=False)
    except Exception as err:                                                       # no usable OpenGL in this environment
        pytest.skip(f"napari window cannot be created here: {err}")
    yield win
    win.viewer.close()


def press(win, key):
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QApplication

    QTest.keyClick(win.viewer.window._qt_viewer, key)
    QApplication.processEvents()


def test_window_answers_with_the_keys(window):
    from qtpy.QtCore import Qt

    win, s = window, window.sess
    header = win.header.text()
    assert "Item 1 / 4" in header and "score" not in header.lower()
    press(win, Qt.Key.Key_A)                                                      # accept
    assert s.answered == {1: "accept"} and s.i == 1
    press(win, Qt.Key.Key_Comma)                                                  # a look at the frame before changes only the image
    assert win.peek == -1 and "BEFORE" in win.header.text() and s.i == 1
    press(win, Qt.Key.Key_S)                                                      # S without a second label is refused ...
    assert win.mode == "split" and win.peek == 0
    press(win, Qt.Key.Key_Return)
    assert s.i == 1 and "own label" in win.header.text()
    d = np.asarray(win.focal.data).copy()
    ys, xs = np.nonzero(d)
    d[ys.min():ys.min() + 2, xs.min():xs.min() + 2] = 2                           # ... and accepted once two labels are painted
    win.focal.data = d
    press(win, Qt.Key.Key_Return)
    assert s.answered[2] == "split" and s.i == 2
    press(win, Qt.Key.Key_E)                                                      # Esc throws the painting away
    win.focal.data = np.zeros_like(np.asarray(win.focal.data))
    press(win, Qt.Key.Key_Escape)
    assert win.mode is None and np.asarray(win.focal.data).sum() > 0 and s.i == 2
    press(win, Qt.Key.Key_D)
    press(win, Qt.Key.Key_U)
    assert s.done and "All 4 items are answered" in win.header.text()
    press(win, Qt.Key.Key_Backspace)                                              # back to the last item to change the answer
    assert s.i == 3 and "answered this one before: unsure" in win.header.text()
    press(win, Qt.Key.Key_A)
    rows = pd.read_csv(s.answers_path, keep_default_na=False)
    assert rows["action"].tolist() == ["accept", "split", "delete", "unsure", "accept"]
    assert rows["mask_path"].tolist() == ["", "masks/item_0002_1.npz", "", "", ""]
    zipped = win.sess.results_path
    assert zipped.name == "results_Ada.zip" and zipped.exists() and "results_Ada.zip" in win.header.text()   # the file to send is named on screen


# ---------------------------------------------------------------- the file that goes back

def paint_two(s):
    m = np.zeros((SIZE, SIZE), np.uint16)
    m[2:5, 3:6] = 1
    m[8:10, 8:10] = 2
    return m


def test_export_is_one_zip_of_this_reviewers_answers_and_their_masks(folder):
    lst, _ = folder
    other = correct.Session(lst, "Someone Else")                     # another person's rows in the same answers.csv stay out
    other.record("delete")
    s = correct.Session(lst, "Ada Lovelace")
    s.go(1); s.record("split", paint_two(s)); s.go(2); s.record("accept")
    s.go(1); s.record("accept")                                       # an earlier split answer is replaced by accept; its mask stays in the log
    out = s.export()
    assert out == lst.parent / "results_Ada_Lovelace.zip"
    with zipfile.ZipFile(out) as z:
        assert sorted(z.namelist()) == ["answers.csv", "manifest.json", "masks/item_0002_1.npz"]       # no sidecars, no review list
        man = json.loads(z.read("manifest.json"))
        rows = pd.read_csv(z.open("answers.csv"), keep_default_na=False)
    assert man["format"] == correct.RESULTS_FORMAT and man["reviewer"] == "Ada Lovelace" and man["list_hash"] == s.lhash
    assert man["n_items"] == 4 and man["n_answered"] == 2 and man["complete"] is False and man["n_rows"] == 3
    assert man["counts"]["accept"] == 2 and man["counts"]["split"] == 0 and man["missing_masks"] == []
    assert set(rows["reviewer"]) == {"Ada Lovelace"} and rows["item_id"].tolist() == [2, 3, 2]
    for col in ("score", "is_random", "track_id"):
        assert col not in rows.columns                                   # nothing that unblinds
    s.go(0); s.record("unsure")                                           # exporting again replaces the file with the whole set so far
    s.export()
    with zipfile.ZipFile(out) as z:
        assert json.loads(z.read("manifest.json"))["n_answered"] == 3
    assert not list(lst.parent.glob("*.tmp"))


def test_returned_file_is_checked_and_unpacked_next_to_the_other_answers(folder, tmp_path):
    lst, _ = folder
    s = correct.Session(lst, "Ada Lovelace")
    s.record("accept"); s.go(1); s.record("split", paint_two(s)); s.go(2); s.record("unsure")
    zipped = s.export()
    review = tmp_path / "mine" / "review"                                 # our copy of the review folder, with the same list
    review.mkdir(parents=True)
    (review / "review_list.csv").write_bytes(lst.read_bytes())
    info = import_answers.import_results(zipped, review)
    dest = info["dest"]
    assert dest.parent == review / "returned" and dest.name.startswith("Ada_Lovelace_") and not info["already_imported"]
    assert info["n_answered"] == 3 and info["complete"] is False and info["n_masks"] == 1 and info["counts"]["unsure"] == 1
    assert sorted(p.name for p in dest.iterdir()) == ["answers.csv", "manifest.json", "masks"]
    back = pd.read_csv(dest / "answers.csv", keep_default_na=False)
    assert back["action"].tolist() == ["accept", "split", "unsure"]
    full = correct.to_full_frame(dest / back["mask_path"][1], (1024, 1024))        # the mask is usable where it landed
    assert full.sum() == paint_two(s).sum()
    again = import_answers.import_results(zipped, review)                  # the same file twice changes nothing
    assert again["already_imported"] and len(list((review / "returned").iterdir())) == 1
    assert not (review / "answers.csv").exists()                           # our own answers are never touched


def test_a_returned_file_that_does_not_belong_is_refused(folder, tmp_path):
    lst, _ = folder
    s = correct.Session(lst, "Ada")
    s.record("split", paint_two(s))
    good = s.export()
    review = tmp_path / "mine" / "review"
    review.mkdir(parents=True)
    moved = pd.read_csv(lst)
    moved.loc[0, "crop_x0_roi"] += 1                                      # a different list: an item moved
    moved.to_csv(review / "review_list.csv", index=False)
    with pytest.raises(SystemExit, match="not the same list"):
        import_answers.import_results(good, review)
    (review / "review_list.csv").write_bytes(lst.read_bytes())

    def rebuilt(drop=(), add=None):
        out = tmp_path / "x.zip"
        with zipfile.ZipFile(good) as z, zipfile.ZipFile(out, "w") as o:
            for n in z.namelist():
                if n not in drop:
                    o.writestr(n, z.read(n))
            for n, data in (add or {}).items():
                o.writestr(n, data)
        return out

    with pytest.raises(SystemExit, match="never has"):
        import_answers.import_results(rebuilt(add={"../outside.txt": b"x"}), review)       # a path that would leave the folder
    with pytest.raises(SystemExit, match="never has"):
        import_answers.import_results(rebuilt(add={"masks/evil.py": b"x"}), review)
    with pytest.raises(SystemExit, match="not in the file"):
        import_answers.import_results(rebuilt(drop=("masks/item_0001_1.npz",)), review)
    with pytest.raises(SystemExit, match="no manifest.json"):
        import_answers.import_results(rebuilt(drop=("manifest.json",)), review)
    notzip = tmp_path / "notes.zip"
    notzip.write_text("hello")
    with pytest.raises(SystemExit, match="not a readable zip"):
        import_answers.import_results(notzip, review)
    assert not (review / "returned").exists()                              # nothing was written by any refused file


def test_the_list_identity_ignores_everything_but_the_item_columns(folder):
    lst, _ = folder
    full = pd.read_csv(lst)
    blinded = tmp = lst.parent / "blinded.csv"
    full[correct.ITEM_COLUMNS].to_csv(blinded, index=False)                       # what a standalone pack ships: no score, no flag
    assert correct.list_hash(blinded) == correct.list_hash(lst)
    full["score"] = 0.5                                                           # a rescored list is still the same list of items
    full.to_csv(tmp.with_name("rescored.csv"), index=False)
    assert correct.list_hash(tmp.with_name("rescored.csv")) == correct.list_hash(lst)
