"""P0: download the two external datasets into data/external/ (read-only afterwards).

    python scripts/fetch_external.py fecral          # Jacobs et al. 2022 masks, Figshare 14691207 (datasets.zip, 1.2 GB)
    python scripts/fetch_external.py shen            # Shen et al. 2021 in-situ video, MDF 10.18126/n9dj-5mk0 (files we can name)
    python scripts/fetch_external.py shen --extra Raw_Data/<name>   # one more MDF path, once its name is known

Large files are fetched as parallel HTTP range requests into `<dest>.part` (a few connections, not dozens: both hosts
are public research servers), resumable through `<dest>.part.json`, verified by MD5 when the host publishes one, then
moved to `<dest>` and made read-only. Provenance (URL, size, md5, time) goes to `<dest>.json`.

The MDF HTTPS endpoint (data.materialsdatafacility.org) serves files but returns an empty body for directories, so the
Shen file list is not discoverable from here. `SHEN_FILES` holds what was found by probing; see data/external/shen_insitu/DATASET.md.
"""

import argparse
import hashlib
import json
import os
import stat
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from defects import io  # noqa: E402

EXT = io.REPO_ROOT / "data" / "external"
FIGSHARE_API = "https://api.figshare.com/v2/articles/{}"
MDF_HTTPS = "https://data.materialsdatafacility.org/mdf_open/shenyolosi_v1.3/"
CHUNK = 16 * 2**20

# Found by probing the MDF HTTPS endpoint (HEAD/Range requests on guessed names); frame numbers are 0-based file names.
SHEN_TEST = [120, 472, 821, 824, 999, 1175]
SHEN_TRAIN = [126, 156, 329, 350, 480, 629, 707, 721, 830, 888, 929, 962, 1166, 1171]   # Frame90.jpg listed in train.txt but not found
SHEN_FILES = (
    [f"Training_and_Testing_Dataset/TEST/Frame{n}.{e}" for n in SHEN_TEST for e in ("jpg", "txt")]
    + ["Training_and_Testing_Dataset/TRAIN/train.txt"]
    + [f"Training_and_Testing_Dataset/TRAIN/Frame{n}.jpg" for n in SHEN_TRAIN]
)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _lock(path: Path) -> None:
    path.chmod(path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def fetch_ranged(get_url, dest: Path, size: int, md5: str | None, workers: int = 6) -> None:
    """Download `size` bytes to `dest` with `workers` parallel range requests. `get_url()` returns a fresh (signed) URL."""
    dest = Path(dest)
    part, state = Path(str(dest) + ".part"), Path(str(dest) + ".part.json")
    if dest.exists() and dest.stat().st_size < size and not part.exists():
        dest.rename(part)                       # a truncated single-stream download: reuse its prefix
    if dest.exists():
        if dest.stat().st_size == size and (md5 is None or _md5(dest) == md5):
            print(f"{dest.name}: already complete")
            return
        raise SystemExit(f"{dest} exists but does not match size/md5; remove it (it is read-only) to refetch")
    done = set(json.loads(state.read_text())["done"]) if state.exists() and part.exists() else set()
    if not part.exists():
        with open(part, "wb") as f:
            f.truncate(size)
    elif part.stat().st_size != size:
        # a plain prefix left by an interrupted single-stream download: keep the whole chunks of it
        have = part.stat().st_size
        done = set(range(have // CHUNK))
        with open(part, "r+b") as f:
            f.truncate(size)
    starts = [s for s in range(0, size, CHUNK) if s // CHUNK not in done]
    print(f"{dest.name}: {size / 2**20:.0f} MiB, {len(starts)} of {-(-size // CHUNK)} chunks to fetch")
    url_box = {"url": get_url(), "t": time.time()}
    t0, n_done = time.time(), 0

    def job(s):
        e = min(s + CHUNK, size) - 1
        for attempt in range(6):
            try:
                if time.time() - url_box["t"] > 600:        # signed URLs expire
                    url_box.update(url=get_url(), t=time.time())
                r = requests.get(url_box["url"], headers={"Range": f"bytes={s}-{e}"}, timeout=120)
                if r.status_code == 403:
                    url_box.update(url=get_url(), t=time.time())
                    continue
                r.raise_for_status()
                if len(r.content) != e - s + 1:
                    continue
                fd = os.open(part, os.O_WRONLY)
                try:
                    os.pwrite(fd, r.content, s)
                finally:
                    os.close(fd)
                return s
            except requests.RequestException:
                time.sleep(2 * (attempt + 1))
        raise RuntimeError(f"chunk at {s} failed")

    with ThreadPoolExecutor(workers) as ex:
        for s in ex.map(job, starts):
            done.add(s // CHUNK)
            n_done += 1
            state.write_text(json.dumps({"done": sorted(done)}))
            if n_done % 8 == 0 or n_done == len(starts):
                print(f"  {len(done)}/{-(-size // CHUNK)} chunks, {n_done * CHUNK / 2**20 / (time.time() - t0):.1f} MiB/s", flush=True)
    got = _md5(part) if md5 else None
    if md5 and got != md5:
        raise SystemExit(f"md5 mismatch for {dest.name}: got {got}, expected {md5}; delete {part} and rerun")
    part.rename(dest)
    state.unlink(missing_ok=True)
    _lock(dest)


def fetch_small(url: str, dest: Path) -> None:
    dest = Path(dest)
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    dest.write_bytes(r.content)
    _lock(dest)


def fecral(workers: int) -> None:
    art = requests.get(FIGSHARE_API.format(14691207), timeout=60).json()
    f = next(x for x in art["files"] if x["name"] == "datasets.zip")
    out = EXT / "fecral_stem"
    out.mkdir(parents=True, exist_ok=True)
    # figshare redirects to a signed S3 URL; ask again whenever it expires
    get_url = lambda: requests.get(f["download_url"], allow_redirects=False, timeout=60).headers["Location"]
    dest = out / "datasets.zip"
    fetch_ranged(get_url, dest, f["size"], f["computed_md5"], workers)
    io.write_sidecar(dest, {"figshare_article": 14691207, "version": art["version"], "doi": art["doi"], "license": art["license"]["name"],
                            "source_url": f["download_url"], "md5": f["computed_md5"]})


def shen(extra: list[str], names: list[str] | None = None) -> None:
    out = EXT / "shen_insitu"
    for rel in (names or SHEN_FILES) + extra:
        dest = out / rel
        if dest.exists():
            continue
        head = requests.head(MDF_HTTPS + rel, timeout=60, allow_redirects=True)   # Content-Range of a ranged GET is "*" here
        if head.status_code != 200:
            print(f"  missing on host ({head.status_code}): {rel}")
            continue
        total = int(head.headers.get("Content-Length", 0))
        if total > 64 * 2**20:
            fetch_ranged(lambda rel=rel: MDF_HTTPS + rel, dest, total, None, 4)
        else:
            fetch_small(MDF_HTTPS + rel, dest)
        print(f"  {rel} ({dest.stat().st_size} bytes)")
    io.write_sidecar(out / "FETCHED", {"doi": "10.18126/n9dj-5mk0", "endpoint": MDF_HTTPS, "license": "CC-BY 4.0"})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("which", choices=["fecral", "shen"])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--extra", nargs="*", default=[], help="shen: additional MDF paths relative to the dataset root")
    a = ap.parse_args()
    fecral(a.workers) if a.which == "fecral" else shen(a.extra)
