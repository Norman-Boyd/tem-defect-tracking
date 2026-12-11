"""scripts/build_review_html.py and scripts/review_tool.html: the pack, then the page driven in a real (headless) browser.

The browser tests need Playwright and a Chromium (`pip install playwright && playwright install chromium`); without them they are skipped.
"""

import importlib.util
import json
import re
import sys
import zipfile
import zlib

import numpy as np
import pandas as pd
import pytest

from defects import io
from test_correct import FIRST, SIZE, folder, paint_two  # noqa: F401  (the fixture: a stability folder in miniature)

correct = sys.modules["correct"] if "correct" in sys.modules else None
spec = importlib.util.spec_from_file_location("build_review_html", io.REPO_ROOT / "scripts" / "build_review_html.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)
correct = build.correct
spec2 = importlib.util.spec_from_file_location("import_answers", io.REPO_ROOT / "scripts" / "import_answers.py")
import_answers = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(import_answers)


def test_pack_holds_the_crops_and_nothing_that_unblinds(folder):
    lst, stack = folder
    pack = build.build_pack(lst)
    assert pack["format"] == build.PACK_FORMAT and pack["crop_size"] == SIZE and pack["list_hash"] == correct.list_hash(lst)
    assert set(pack) == {"format", "list_hash", "crop_size", "created_utc", "git_commit", "items"}
    assert [it["item_id"] for it in pack["items"]] == [1, 2, 3, 4] and all(set(it) == {"item_id", "blob"} for it in pack["items"])
    items = correct.load_items(lst)
    src = correct.Source(lst)
    for it, (_, row) in zip(pack["items"], items.iterrows()):
        got = build.unpack_item(zlib.decompress(__import__("base64").b64decode(it["blob"])), SIZE)
        want = src.crop(row)
        lo, hi = want["limits"]
        np.testing.assert_array_equal(got["focal"], want["focal"])
        assert got["has"] == [im is not None for im in want["images"]]
        for k in range(3):
            if want["images"][k] is not None:
                np.testing.assert_array_equal(got["frames"][k], np.clip(np.rint((want["images"][k] - lo) / (hi - lo) * 255), 0, 255).astype(np.uint8))
        assert ((got["others"] > 0) == (want["others"] > 0)).all() and ((got["ref"] > 0) == (want["ref"] > 0)).all()
        assert got["others"].max() <= len(np.unique(want["others"][want["others"] > 0]))           # renumbered within the crop
    text = json.dumps(pack)
    for secret in ("score", "is_random", "track", "missing", "depth", "gb_dist", "y_full", "x_full"):
        assert secret not in text


def test_the_page_contains_the_pack_once_and_no_scores(folder, tmp_path):
    lst, _ = folder
    out = build.build_html(lst, tmp_path / "page.html")
    html = out.read_text(encoding="utf-8")
    assert build.MARK not in html and html.count('id="pack"') == 1
    assert re.search(r'"list_hash":"' + correct.list_hash(lst) + '"', html)
    full = pd.read_csv(lst)
    for col in ("score", "is_random", "score_rank", "track_id"):
        assert col not in html.split('id="pack"')[0] and col not in html.split("</script>", 1)[1].split("<script>")[0]


# ---------------------------------------------------------------- the page in a browser

@pytest.fixture(scope="module", params=["chromium", "firefox"])
def browser(request):
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as p:
        try:
            b = getattr(p, request.param).launch()
        except Exception as err:
            pytest.skip(f"no {request.param} for Playwright here: {str(err)[:80]}")
        yield b
        b.close()


@pytest.fixture
def page(browser, folder, tmp_path):
    lst, _ = folder
    html = build.build_html(lst, tmp_path / "defect_review.html")
    ctx = browser.new_context(viewport={"width": 1280, "height": 900}, accept_downloads=True)
    pg = ctx.new_page()
    pg.errors = []
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.on("console", lambda m: pg.errors.append(m.text) if m.type == "error" else None)
    pg.goto(html.as_uri())
    pg.wait_for_selector("#name")
    pg.html_path, pg.lst = html, lst
    yield pg
    ctx.close()


def start(pg, name="Jane Doe"):
    pg.fill("#name", name)
    pg.click("#start")
    pg.wait_for_function("document.getElementById('overlay').className.indexOf('open') < 0")


def canvas_point(pg, dx, dy):
    """Screen position of the pixel (dx, dy) of the crop: the page fits the crop into the canvas, centred."""
    box = pg.locator("#cv").bounding_box()
    k = min(box["width"], box["height"]) / SIZE * 0.98
    x0, y0 = box["x"] + (box["width"] - SIZE * k) / 2, box["y"] + (box["height"] - SIZE * k) / 2
    return x0 + (dx + 0.5) * k, y0 + (dy + 0.5) * k


def paint_pixels(pg, pixels):
    for dx, dy in pixels:
        x, y = canvas_point(pg, dx, dy)
        pg.mouse.move(x, y)
        pg.mouse.down()
        pg.mouse.up()


def test_page_answers_with_keys_and_hands_back_a_file_the_importer_accepts(page, tmp_path):
    pg = page
    start(pg)
    assert "Item 1 / 4" in pg.inner_text("#header") and "score" not in pg.inner_text("body").lower().replace("scoring", "")
    pg.keyboard.press("a")                                            # accept
    assert "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("Comma")                                        # a look at the frame before changes only the picture
    assert "BEFORE" in pg.inner_text("#header")
    pg.keyboard.press("s")                                            # split with only one label is refused ...
    pg.keyboard.press("Enter")
    assert "own label" in pg.inner_text("#header") and "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("x")                                            # ... and works once a second label is painted with the mouse
    pg.keyboard.press("x")
    pg.keyboard.press("BracketRight")
    paint_pixels(pg, [(8, 6), (9, 6), (8, 7)])                         # inside the 10 x 10 outline at (4..13, 6..15) of the crop
    pg.keyboard.press("Enter")
    assert "Item 3 / 4" in pg.inner_text("#header")
    pg.keyboard.press("d")
    with pg.expect_download() as first:
        pg.keyboard.press("u")                                        # the last answer saves the file and tells where it is
    assert "All 4 items are answered" in pg.inner_text("#header") and "results_Jane_Doe.zip" in pg.inner_text("#header")
    assert "Your answers are saved" in pg.inner_text("#card") and "results_Jane_Doe.zip" in pg.inner_text("#card")
    pg.keyboard.press("Backspace")                                    # keys are ignored while the message is open ...
    assert "All 4 items are answered" in pg.inner_text("#header")
    pg.click("#ok")
    pg.keyboard.press("Backspace")                                    # ... then back to the last item to change the answer
    assert "answered this one before: unsure" in pg.inner_text("#header")
    with pg.expect_download() as dl:
        pg.keyboard.press("a")                                        # which ends the review again and saves a new file
    with zipfile.ZipFile(first.value.path()) as z:
        assert json.loads(z.read("manifest.json"))["n_rows"] == 4 and json.loads(z.read("manifest.json"))["complete"] is True
    path = tmp_path / "results.zip"
    dl.value.save_as(path)
    assert dl.value.suggested_filename == "results_Jane_Doe.zip"
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        manifest = json.loads(z.read("manifest.json"))
        rows = pd.read_csv(z.open("answers.csv"), keep_default_na=False)
    assert names == ["manifest.json", "answers.csv", "masks/item_0002_1.npy"]
    assert manifest["format"] == correct.RESULTS_FORMAT and manifest["complete"] is True and manifest["list_hash"] == correct.list_hash(pg.lst)
    assert rows["action"].tolist() == ["accept", "split", "delete", "unsure", "accept"] and rows["item_id"].tolist() == [1, 2, 3, 4, 4]
    assert list(rows.columns) == correct.ANSWER_COLUMNS and (rows["reviewer"] == "Jane Doe").all()
    assert not pg.errors

    # the returned file goes through the same importer as correct.py's, and the mask maps back to full-frame pixels
    review = tmp_path / "mine" / "review"
    review.mkdir(parents=True)
    (review / "review_list.csv").write_bytes(pg.lst.read_bytes())
    info = import_answers.import_results(path, review)
    assert info["complete"] and info["n_masks"] == 1 and info["converted_npy"] == 1 and info["counts"] == {"accept": 2, "delete": 1, "edit": 0, "split": 1, "add": 0, "unsure": 0}
    back = pd.read_csv(info["dest"] / "answers.csv", keep_default_na=False)
    mask_file = info["dest"] / back.loc[back["action"] == "split", "mask_path"].iloc[0]
    assert mask_file.suffix == ".npz"
    with np.load(mask_file) as z:
        assert z["mask"].shape == (SIZE, SIZE) and z["mask"].dtype == np.uint16 and str(z["action"]) == "split" and int(z["crop_y0_full"]) == 131
    full = correct.to_full_frame(mask_file, (1024, 1024))
    assert set(np.unique(full)) == {0, 1, 2}
    ys, xs = np.nonzero(full == 2)
    assert ys.min() >= 131 and xs.min() >= 379                          # the painted label sits inside the item's crop, at its full-frame offset


def test_painting_modes_keys_and_undo(page):
    pg = page
    start(pg)
    pg.keyboard.press("e")
    assert "EDIT" in pg.inner_text("#header")
    pg.keyboard.press("Enter")                                        # an edit that leaves the outline as it was is a valid edit
    assert "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("m")                                            # add needs a new (not orange) label
    pg.keyboard.press("Enter")
    assert "new label" in pg.inner_text("#header") and "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("e")
    pg.keyboard.press("x")                                            # erase every pixel of the outline: nothing is left to save
    for dx in range(3, 16, 2):                                        # a 3 px brush every 2 px covers the whole 10 x 10 outline at (6..15, 4..13)
        for dy in range(3, 16, 2):                                    # (all inside the 16 x 16 crop: a click below it would hit the status bar)
            paint_pixels(pg, [(dx, dy)])
    pg.keyboard.press("Enter")
    assert "Nothing is painted" in pg.inner_text("#header") and "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("Control+z")                                    # undo strokes until something is painted again
    for _ in range(40):
        pg.keyboard.press("Control+z")
    pg.keyboard.press("Enter")
    assert "Item 3 / 4" in pg.inner_text("#header")
    pg.keyboard.press("s")
    pg.keyboard.press("Escape")                                       # Esc throws the painting away and shows the item as it was
    assert "SPLIT" not in pg.inner_text("#header") and "Item 3 / 4" in pg.inner_text("#header")
    pg.keyboard.press("Period")                                       # item 3 is the last frame of the stack: nothing after it
    assert "no frame there" in pg.inner_text("#header")
    pg.keyboard.press("Comma"); pg.keyboard.press("Comma")             # one frame back is as far as it goes
    assert "BEFORE" in pg.inner_text("#header")
    pg.keyboard.press("Period")                                       # back on the judged frame
    assert "BEFORE" not in pg.inner_text("#header") and "AFTER" not in pg.inner_text("#header")
    assert not pg.errors


def test_a_held_key_answers_only_once_and_progress_survives_a_reload(page):
    pg = page
    start(pg, "Ada")
    pg.keyboard.down("a")
    for _ in range(5):
        pg.keyboard.down("a")                                         # auto-repeat of a held key
    pg.keyboard.up("a")
    assert "Item 2 / 4" in pg.inner_text("#header")
    pg.keyboard.press("e")
    pg.keyboard.press("Enter")
    pg.reload()
    pg.wait_for_selector("#name")
    assert "answered 2 of 4" in pg.inner_text("#card") and pg.input_value("#name") == "Ada"
    pg.click("#start")
    pg.wait_for_function("document.getElementById('overlay').className.indexOf('open') < 0")
    assert "Item 3 / 4" in pg.inner_text("#header")                    # resumes at the first unanswered item
    pg.keyboard.press("Backspace")
    assert "answered this one before: edit" in pg.inner_text("#header")
    assert not pg.errors


def test_the_picture_stays_fitted_when_the_header_grows_and_not_after_zooming(page):
    pg = page
    pg.set_viewport_size({"width": 700, "height": 600})                # narrow: the hint under the keys wraps to a third line
    start(pg)
    inside = """() => { const v = window.__review.view, c = document.getElementById('cv'), n = %d;
        return v.tx >= -0.5 && v.ty >= -0.5 && v.tx + n * v.k <= c.clientWidth + 0.5 && v.ty + n * v.k <= c.clientHeight + 0.5; }""" % SIZE
    assert pg.evaluate(inside)
    pg.keyboard.press("e")                                            # the header grows, the canvas shrinks
    pg.wait_for_timeout(100)
    assert pg.evaluate(inside)
    pg.set_viewport_size({"width": 1100, "height": 500})
    pg.wait_for_timeout(100)
    assert pg.evaluate(inside)
    box = pg.locator("#cv").bounding_box()
    pg.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2)
    pg.mouse.wheel(0, -600)                                           # zoomed in by hand: a resize must not undo it
    pg.wait_for_timeout(100)
    k = pg.evaluate("window.__review.view.k")
    pg.set_viewport_size({"width": 900, "height": 700})
    pg.wait_for_timeout(100)
    assert pg.evaluate("window.__review.view.fitted") is False and pg.evaluate("window.__review.view.k") == k
    pg.click("#tReset")
    assert pg.evaluate("window.__review.view.fitted") is True and pg.evaluate(inside)
    assert not pg.errors


def test_the_outline_opacity_slider_reaches_zero(page):
    pg = page
    start(pg)
    assert pg.get_attribute("#opacity", "min") == "0"
    orange = """() => { const c = document.getElementById('cv'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
        let n = 0; for (let k = 0; k < d.length; k += 4) if (d[k] > d[k + 2] + 40) n++; return n; }"""      # the outline is orange, nothing else is
    def set_opacity(v):
        pg.eval_on_selector("#opacity", "(el, v) => { el.value = v; el.dispatchEvent(new Event('input')); }", v)
        pg.wait_for_timeout(50)
    set_opacity(1)
    assert pg.evaluate(orange) > 0
    set_opacity(0)
    assert pg.evaluate("window.__review.st.opacity") == 0 and pg.inner_text("#opVal") == "0.00"
    assert pg.evaluate(orange) == 0
    pg.keyboard.press("e")                                            # painting starts at 0.5 again, so a painter is never left blind
    assert pg.evaluate("window.__review.st.opacity") == 0.5
    assert not pg.errors
