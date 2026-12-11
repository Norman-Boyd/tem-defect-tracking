"""Stack, config, metadata and sidecar I/O.

Every stage reads files written by the previous stage, so this module is the only place
that knows about file formats. Coordinates are pixels and frame indices throughout.

Memory rule: a full stack is never held in RAM (the dev clip is 2.3 GiB as uint8, 9.2 GiB as float32, on a
~15 GiB machine). `open_stack` gives a lazy view (memmap / zarr / streaming video), `iter_frames` walks it
one frame at a time, `stack_stats` reduces it in chunks, and `load_stack` is only for crops and short
sub-ranges: it sizes its output from the headers first and refuses requests above `max_bytes`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import struct
import subprocess
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
VIDEO_SUFFIXES = {".avi", ".mp4", ".mov", ".mkv"}
CODE_PATHS = ["src", "scripts", "configs", "stabilization", "environment.yml"]
DEFAULT_MAX_LOAD_BYTES = 2**30   # load_stack refuses to build an array bigger than this (1 GiB)


# ---------------------------------------------------------------- config / paths

def load_config(path: str | Path | None = None) -> dict:
    path = Path(path) if path else REPO_ROOT / "configs" / "default.yaml"
    with open(path) as f:
        return yaml.safe_load(f)


def data_dir(cfg: dict, *parts: str) -> Path:
    """`data/<parts...>` under the configured data root (relative roots are relative to the repo)."""
    root = Path(cfg.get("paths", {}).get("data_root", "data")).expanduser()
    if not root.is_absolute():
        root = REPO_ROOT / root
    return root.joinpath(*parts)


def load_meta(path_or_vid: str | Path, cfg: dict | None = None) -> dict:
    """Read `data/raw/<vid>/meta.yaml`. Accepts a video id or a path to the yaml.

    Unknown values are `None`, never a guessed default (nm_per_px and s_per_frame are only needed
    in analysis, where `require_meta` should be used to fail loudly).
    """
    p = Path(path_or_vid)
    if p.suffix not in {".yaml", ".yml"}:
        p = data_dir(cfg or load_config(), "raw", str(path_or_vid), "meta.yaml")
    with open(p) as f:
        return yaml.safe_load(f)


def require_meta(meta: dict, *keys: str) -> None:
    missing = [k for k in keys if meta.get(k) is None]
    if missing:
        raise ValueError(f"meta.yaml is missing {missing}; fill them in before converting px/frames to nm/s")


# ---------------------------------------------------------------- header-only probes

def _riff_walk(f, end: int, found: dict) -> None:
    """Walk RIFF chunk headers up to `end`, recording the AVI header chunks and every video frame's
    (offset, size). Seeks over all payloads: no pixel data is read or decoded."""
    while f.tell() + 8 <= end:
        pos = f.tell()
        cid, size = struct.unpack("<4sI", f.read(8))
        body_end = min(pos + 8 + size, end)
        if cid in (b"RIFF", b"LIST"):
            kind = f.read(4)
            if kind == b"movi":
                _scan_movi(f, body_end, found)
            else:
                _riff_walk(f, body_end, found)
        elif cid in (b"avih", b"strh", b"strf"):
            found.setdefault(cid.decode(), []).append(f.read(min(size, 64)))
        f.seek(body_end + (size & 1))


def _scan_movi(f, end: int, found: dict) -> None:
    frames = found.setdefault("frames", [])
    while f.tell() + 8 <= end:
        pos = f.tell()
        cid, size = struct.unpack("<4sI", f.read(8))
        if cid == b"LIST":              # 'rec ' lists: their children follow inline
            f.read(4)
            continue
        if cid[2:4] in (b"dc", b"db"):  # compressed / uncompressed video frame
            frames.append((pos + 8, size))
        f.seek(pos + 8 + size + (size & 1))


def _jpeg_header(f, offset: int, size: int) -> dict | None:
    """Precision, size and component count from a JPEG's SOF marker (a few KB of header, not the scan)."""
    f.seek(offset)
    b = f.read(min(size, 8192))
    i = 2 if b[:2] == b"\xff\xd8" else 0
    while i + 4 <= len(b):
        if b[i] != 0xFF:
            return None
        m, seglen = b[i + 1], struct.unpack(">H", b[i + 2:i + 4])[0]
        if 0xC0 <= m <= 0xCF and m not in (0xC4, 0xC8, 0xCC):  # SOFn
            prec, h, w, nc = struct.unpack(">BHHB", b[i + 4:i + 10])
            return {"precision_bits": prec, "width": w, "height": h, "components": nc}
        i += 2 + seglen
    return None


def probe_avi(path: str | Path) -> dict:
    """Shape, frame count, bit depth and codec of an AVI from its headers only.

    `n_frames` is counted from the frame chunks in the file (what a decoder will actually yield);
    `declared_frames` is what the main header claims. They should agree.
    """
    path = Path(path).expanduser()
    found: dict = {}
    with open(path, "rb") as f:
        f.seek(0, 2)
        size = f.tell()
        f.seek(0)
        _riff_walk(f, size, found)
        if "avih" not in found or not found.get("frames"):
            raise ValueError(f"{path}: not a readable AVI (no main header or no video frames)")
        usec, _, _, _, declared, _, n_streams, _, w, h = struct.unpack("<10I", found["avih"][0][:40])
        vid = next(k for k, s in enumerate(found["strh"]) if s[:4] == b"vids")
        _, handler, _, _, _, _, scale, rate, _, length, _, _, _ = struct.unpack("<4s4sIHHIIIIIIII", found["strh"][vid][:48])
        _, bw, bh, planes, bits, codec, _ = struct.unpack("<IiiHH4sI", found["strf"][vid][:24])
        first_off, first_size = found["frames"][0]
        jpeg = _jpeg_header(f, first_off, first_size) if codec in (b"MJPG", b"mjpg") else None
    sizes = [s for _, s in found["frames"]]
    return {
        "container": "avi", "file_bytes": size, "n_frames": len(sizes), "declared_frames": declared,
        "stream_length": length, "width": w, "height": abs(bh) or h, "fps": rate / scale if scale else None,
        "container_bit_count": bits, "fourcc": codec.decode("latin1"), "handler": handler.decode("latin1"),
        "n_streams": n_streams, "compressed_bytes": sum(sizes), "jpeg": jpeg,
    }


def probe_video(path: str | Path) -> dict:
    """Container-level facts (shape, frame count, codec) without decoding a frame."""
    path = Path(path).expanduser()
    if path.suffix.lower() == ".avi":
        return probe_avi(path)
    import cv2

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    info = {
        "container": path.suffix.lower().lstrip("."), "file_bytes": path.stat().st_size,
        "n_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), "declared_frames": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(cap.get(cv2.CAP_PROP_FPS)), "fourcc": "".join(chr((code >> 8 * i) & 255) for i in range(4)),
        "frame_count_is_estimate": True,
    }
    cap.release()
    return info


# ---------------------------------------------------------------- lazy stacks

def _frame_slice(frames) -> slice:
    if frames in (None, "all"):
        return slice(None)
    start, end = frames  # half-open [start, end), like Python slicing
    return slice(start, end)


def _crop_slices(crop) -> tuple[slice, slice]:
    if crop in (None, "full"):
        return slice(None), slice(None)
    y0, y1, x0, x1 = crop  # half-open, px
    return slice(y0, y1), slice(x0, x1)


def _frame_range(frames, n: int) -> tuple[int, int]:
    start, stop, step = _frame_slice(frames).indices(n)
    if step != 1:
        raise ValueError("frames must be a contiguous [start, end) range")
    return start, max(start, stop)


class VideoStack:
    """Lazy T×H×W uint8 view of a video file, shaped from its headers. It holds at most one decoded frame.

    There is deliberately no random access or `np.asarray`: seeking is unreliable for inter-frame codecs,
    and an accidental `np.asarray(stack)` is exactly the full-clip load this class exists to prevent. Walk it
    with `iter_frames`, or call `decode_video_to_npy` to get a memory-mapped array when random access is needed.
    """

    dtype = np.dtype(np.uint8)
    ndim = 3

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()
        self.info = probe_video(self.path)
        self.shape = (self.info["n_frames"], self.info["height"], self.info["width"])
        self.color_frames = 0   # decoded frames whose 3 channels differed (collapsed with cvtColor, not exactly)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, _):
        raise TypeError("VideoStack is sequential; use iter_frames(stack) or decode_video_to_npy(...)")

    def __array__(self, *a, **k):
        raise TypeError("refusing to decode a whole video into memory; use iter_frames or decode_video_to_npy")

    def _gray(self, frame: np.ndarray) -> np.ndarray:
        """Collapse a decoded frame to one channel. Greyscale video is stored as 3 identical channels (checked
        per frame): take channel 0 exactly in that case instead of re-weighting (and re-rounding) it."""
        import cv2

        if frame.ndim == 2:
            return frame
        if np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 0], frame[..., 2]):
            return frame[..., 0]
        self.color_frames += 1
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def iter_decoded(self, start: int = 0, stop: int | None = None):
        """Yield (index, 2-D uint8 frame) for [start, stop), decoding sequentially."""
        import cv2

        stop = len(self) if stop is None else stop
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video: {self.path}")
        try:
            for i in range(start):
                if not cap.grab():
                    raise ValueError(f"{self.path}: decoder ended at frame {i} while skipping to {start}")
            for i in range(start, stop):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"{self.path}: decoder ended at frame {i}; the header says {len(self)} frames")
                yield i, np.ascontiguousarray(self._gray(frame))
        finally:
            cap.release()


def open_stack(path: str | Path):
    """Lazy T×H×W view of a stack on disk: np.memmap (.npy, contiguous .tif), zarr array (.zarr, or a
    compressed .tif) or VideoStack. Nothing is read until you index it. Indexing a memmap returns
    read-only views into the file; copy before modifying."""
    path = Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix in VIDEO_SUFFIXES:
        return VideoStack(path)
    if suffix in {".tif", ".tiff"}:
        import tifffile

        try:
            arr = tifffile.memmap(path, mode="r")
        except ValueError:      # compressed or non-contiguous pages cannot be memory-mapped
            import zarr

            arr = zarr.open(tifffile.imread(path, aszarr=True), mode="r")
    elif suffix == ".zarr":
        import zarr

        arr = zarr.open_array(path, mode="r")
    elif suffix == ".npy":
        arr = np.load(path, mmap_mode="r")
    else:
        raise ValueError(f"Unsupported stack format: {path}")
    if arr.ndim == 2:
        arr = arr[None]
    if arr.ndim != 3:
        raise ValueError(f"Expected a T×H×W stack, got shape {arr.shape} from {path}")
    return arr


def iter_frames(stack, frames=None, crop=None, dtype=None):
    """Yield (frame_index, 2-D array) one frame at a time from a path or an `open_stack` result.

    frames: None/"all" or half-open [start, end). crop: None/"full" or half-open [y0, y1, x0, x1] in px.
    dtype=None keeps the stored dtype (for memmaps the frame is then a view into the file).
    """
    if isinstance(stack, (str, Path)):
        stack = open_stack(stack)
    ys, xs = _crop_slices(crop)
    start, stop = _frame_range(frames, stack.shape[0])
    src = stack.iter_decoded(start, stop) if isinstance(stack, VideoStack) else ((i, stack[i]) for i in range(start, stop))
    for i, fr in src:
        fr = fr[ys, xs]
        yield i, (fr if dtype is None else np.asarray(fr, dtype=dtype))


def load_stack(path: str | Path, frames=None, crop=None, dtype=np.float32, max_bytes: int | None = DEFAULT_MAX_LOAD_BYTES) -> np.ndarray:
    """Load a *small* T×H×W piece of a stack (crop and/or short frame range) into memory.

    The output is sized from the headers before anything is read, preallocated, and filled frame by frame,
    so peak memory is the result plus one frame (no list-of-frames + np.stack doubling). A request whose
    result would exceed `max_bytes` (default 1 GiB; None disables the check) raises MemoryError.

    frames: None/"all" or half-open [start, end). crop: None/"full" or half-open [y0, y1, x0, x1] in px.
    dtype: float32 by default (the stack contract); dtype=None keeps the stored dtype (uint8 for video).
    """
    stack = open_stack(path)
    start, stop = _frame_range(frames, stack.shape[0])
    ys, xs = _crop_slices(crop)
    h, w = len(range(*ys.indices(stack.shape[1]))), len(range(*xs.indices(stack.shape[2])))
    shape = (stop - start, h, w)
    out_dtype = np.dtype(stack.dtype if dtype is None else dtype)
    need = int(np.prod(shape)) * out_dtype.itemsize
    if shape[0] == 0 or h == 0 or w == 0:
        raise ValueError(f"No frames/pixels selected from {path} (frames={frames}, crop={crop}, stack {stack.shape})")
    if max_bytes is not None and need > max_bytes:
        raise MemoryError(
            f"load_stack({Path(path).name}, frames={frames}, crop={crop}) would allocate {need / 2**30:.2f} GiB "
            f"(limit {max_bytes / 2**30:.2f} GiB). Stream it with iter_frames(), reduce frames/crop, or pass "
            f"max_bytes explicitly if you really mean it.")
    out = np.empty(shape, out_dtype)
    for k, (_, fr) in enumerate(iter_frames(stack, frames, crop, dtype=out_dtype)):
        out[k] = fr
    return out


def load_clip(clip: dict, dtype=np.float32, max_bytes: int | None = DEFAULT_MAX_LOAD_BYTES) -> np.ndarray:
    """Load the raw frames described by a `dev_clip` config block (subject to the same size guard)."""
    return load_stack(clip["source_path"], frames=clip.get("frames"), crop=clip.get("crop"), dtype=dtype,
                      max_bytes=max_bytes)


def stack_stats(stack, chunk_frames: int = 4) -> dict:
    """min, max, mean, std (population) over every voxel, reduced `chunk_frames` frames at a time in float64
    with Chan's pairwise merge. Peak extra memory is ~2 float64 chunks, whatever the stack size.
    (`stack.std(dtype=float64)` instead allocates a float64 copy of the whole stack.)"""
    if isinstance(stack, (str, Path)):
        stack = open_stack(stack)
    n, mean, m2, lo, hi = 0, 0.0, 0.0, np.inf, -np.inf
    batch = []

    def merge(block):
        nonlocal n, mean, m2, lo, hi
        x = np.asarray(block, dtype=np.float64)
        bn, bm = x.size, x.mean()
        bm2 = float(((x - bm) ** 2).sum())
        delta, tot = bm - mean, n + bn
        mean += delta * bn / tot
        m2 += bm2 + delta**2 * n * bn / tot
        n = tot
        lo, hi = min(lo, float(x.min())), max(hi, float(x.max()))

    for _, fr in iter_frames(stack):
        batch.append(fr)
        if len(batch) == chunk_frames:
            merge(np.stack(batch))
            batch = []
    if batch:
        merge(np.stack(batch))
    return {"shape": list(stack.shape), "dtype": str(stack.dtype), "min": lo, "max": hi, "mean": mean,
            "std": float(np.sqrt(m2 / n))}


def decode_video_to_npy(src: str | Path, out: str | Path, frames=None, crop=None, flush_every: int = 64) -> dict:
    """Decode a video once, sequentially, into a uint8 `.npy` that can be memory-mapped (`open_stack`).

    One frame is in flight at a time; the output is written through a memmap that is flushed every
    `flush_every` frames so dirty pages do not pile up. Written to `<out>.partial` and renamed only when the
    decoded frame count matches the header, so a crash never leaves a half-written file under the final name.
    Returns a summary (frames, shape, frames with non-identical channels) for the sidecar.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    vs = VideoStack(src)
    start, stop = _frame_range(frames, len(vs))
    ys, xs = _crop_slices(crop)
    h, w = len(range(*ys.indices(vs.shape[1]))), len(range(*xs.indices(vs.shape[2])))
    tmp = out.with_name(out.name + ".partial")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(stop - start, h, w))
    n, complete = 0, False
    try:
        for i, fr in iter_frames(vs, [start, stop], crop):
            mm[i - start] = fr
            n += 1
            if n % flush_every == 0:
                mm.flush()
        if n != stop - start:
            raise ValueError(f"decoded {n} frames, expected {stop - start}")
        mm.flush()
        complete = True
    finally:
        del mm
        if complete:
            os.replace(tmp, out)
        else:
            tmp.unlink(missing_ok=True)
    return {"frames": n, "shape": [n, h, w], "dtype": "uint8", "frames_with_nonidentical_channels": vs.color_frames}


# ---------------------------------------------------------------- writing

def save_tiff(path: str | Path, stack: np.ndarray) -> Path:
    """Write an in-memory T×H×W stack as a multi-page BigTIFF (opens as a stack in Fiji and napari).
    For anything clip-sized use `save_tiff_stream`."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, stack, bigtiff=True, metadata={"axes": "TYX"})
    return path


def save_tiff_stream(path: str | Path, frames) -> Path:
    """Write an iterable of 2-D frames as one contiguous BigTIFF stack without holding it in memory."""
    import tifffile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tifffile.TiffWriter(path, bigtiff=True) as tw:
        for frame in frames:
            tw.write(frame, contiguous=True)
    return path


def create_zarr(path: str | Path, shape: tuple, dtype, chunks: tuple | None = None):
    """Create an empty zarr array to fill frame by frame (`z[i] = frame`), one frame per chunk by default
    (fast to scrub in napari). Written as zarr format 2 so napari, Fiji and older zarr readers on the
    Windows side can open it."""
    import zarr

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if chunks is None:
        chunks = (1,) + tuple(shape[1:]) if len(shape) == 3 else tuple(shape)
    kw = {"zarr_format": 2} if int(zarr.__version__.split(".")[0]) >= 3 else {}
    return zarr.open_array(path, mode="w", shape=shape, chunks=chunks, dtype=dtype, **kw)


def save_zarr(path: str | Path, arr: np.ndarray, chunks: tuple | None = None) -> Path:
    """Write an in-memory array as a zarr directory (see `create_zarr`). For clip-sized stacks fill a
    `create_zarr` array frame by frame instead."""
    z = create_zarr(path, arr.shape, arr.dtype, chunks)
    z[...] = arr
    return Path(path)


# ---------------------------------------------------------------- provenance

def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True, check=True)
        return r.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def git_state() -> dict:
    """Commit hash plus whether the code that produced an output differs from it. Untracked files under
    src/, scripts/, configs/ and stabilization/ count as dirty: the hash alone would not reproduce them."""
    changes = _git("status", "--porcelain", "--", *CODE_PATHS)
    return {"commit": _git("rev-parse", "HEAD"), "code_dirty": bool(changes) if changes is not None else None}


def _rel(p: str | Path) -> str:
    p = Path(p).expanduser().resolve()
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _jsonable(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def write_sidecar(out_path: str | Path, cfg: dict, inputs: list | tuple = (), extra: dict | None = None) -> Path:
    """Write `<out_path>.json` recording how `out_path` was produced: config, git commit, inputs, time.

    `cfg` is whatever parameters the stage used (a section is fine). `inputs` are file or directory
    paths; files also get their size and mtime so a silently changed input is detectable.
    """
    import platform

    in_info = []
    for p in inputs:
        q = Path(p).expanduser()
        rec = {"path": _rel(q)}
        if q.is_file():
            st = q.stat()
            rec |= {"size_bytes": st.st_size, "mtime_utc": dt.datetime.fromtimestamp(st.st_mtime, dt.UTC).isoformat()}
        in_info.append(rec)

    payload = {
        "output": _rel(out_path),
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "git": git_state(),
        "python": platform.python_version(),
        "inputs": in_info,
        "config": cfg,
    }
    if extra:
        payload |= extra
    side = Path(str(out_path) + ".json")
    side.parent.mkdir(parents=True, exist_ok=True)
    side.write_text(json.dumps(payload, indent=2, default=_jsonable))
    return side
