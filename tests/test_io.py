import json
import time
import tracemalloc

import cv2
import numpy as np
import pytest
import tifffile
import yaml

from defects import io, memory


@pytest.fixture
def stack():
    rng = np.random.default_rng(0)
    return rng.normal(size=(5, 24, 32)).astype(np.float32)


@pytest.fixture
def video(tmp_path):
    """6-frame 64x48 MJPEG AVI of flat grey frames at 40, 60, ... 140 (MJPEG is lossy: values are approximate)."""
    p = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"), 7, (64, 48), isColor=False)
    assert w.isOpened()
    for t in range(6):
        w.write(np.full((48, 64), 40 + 20 * t, np.uint8))
    w.release()
    return p


def _peak_alloc(fn):
    tracemalloc.start()
    try:
        out = fn()
        return out, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def test_tiff_roundtrip_with_frames_and_crop(tmp_path, stack):
    p = io.save_tiff(tmp_path / "a.tif", stack)
    assert np.array_equal(io.load_stack(p), stack)
    sub = io.load_stack(p, frames=[1, 4], crop=[2, 10, 4, 20])
    assert np.array_equal(sub, stack[1:4, 2:10, 4:20])


def test_tiff_stream_matches_save_tiff(tmp_path, stack):
    p = io.save_tiff_stream(tmp_path / "s.tif", (f for f in stack))
    out = io.load_stack(p)
    assert out.shape == stack.shape and np.array_equal(out, stack)


def test_open_stack_tiff_is_memmapped_and_compressed_tiff_falls_back(tmp_path, stack):
    p = io.save_tiff_stream(tmp_path / "s.tif", (f for f in stack))
    m = io.open_stack(p)
    assert isinstance(m, np.memmap) and m.shape == stack.shape and np.array_equal(m[2], stack[2])
    c = tmp_path / "c.tif"
    tifffile.imwrite(c, stack, compression="zlib")      # cannot be memory-mapped
    z = io.open_stack(c)
    assert not isinstance(z, np.memmap) and z.shape == stack.shape and np.array_equal(z[3], stack[3])


def test_zarr_roundtrip_and_one_frame_chunks(tmp_path, stack):
    import zarr

    p = io.save_zarr(tmp_path / "a.zarr", stack)
    assert np.array_equal(io.load_stack(p), stack)
    assert zarr.open_array(p, mode="r").chunks == (1, 24, 32)
    assert np.array_equal(io.load_stack(p, frames=[2, 3], crop=[0, 5, 0, 5]), stack[2:3, :5, :5])


def test_npy_and_dtype_none(tmp_path):
    a = (np.arange(2 * 4 * 6) % 200).astype(np.uint8).reshape(2, 4, 6)
    np.save(tmp_path / "a.npy", a)
    assert io.load_stack(tmp_path / "a.npy").dtype == np.float32
    assert io.load_stack(tmp_path / "a.npy", dtype=None).dtype == np.uint8


def test_probe_avi_reads_headers_without_decoding(video, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("header probe must not open a decoder")

    monkeypatch.setattr(cv2, "VideoCapture", boom)
    info = io.probe_video(video)
    assert (info["n_frames"], info["declared_frames"]) == (6, 6)
    assert (info["width"], info["height"], info["fourcc"]) == (64, 48, "MJPG")
    assert info["fps"] == pytest.approx(7)
    assert info["jpeg"]["precision_bits"] == 8 and (info["jpeg"]["width"], info["jpeg"]["height"]) == (64, 48)
    vs = io.open_stack(video)
    assert vs.shape == (6, 48, 64) and vs.dtype == np.uint8


def test_video_stack_refuses_whole_clip_conversion(video):
    vs = io.open_stack(video)
    with pytest.raises(TypeError):
        np.asarray(vs)
    with pytest.raises(TypeError):
        vs[0]


def test_video_iter_frames_native_dtype_ranges_and_crop(video):
    got = list(io.iter_frames(video, frames=[2, 5], crop=[0, 10, 0, 20]))
    assert [i for i, _ in got] == [2, 3, 4]
    assert all(f.shape == (10, 20) and f.dtype == np.uint8 for _, f in got)
    assert np.allclose([f.mean() for _, f in got], 40 + 20 * np.array([2, 3, 4]), atol=3)
    vs = io.open_stack(video)
    list(io.iter_frames(vs))
    assert vs.color_frames == 0          # greyscale stored as identical channels, taken exactly


def test_load_stack_video_dtype_and_values(video):
    s = io.load_stack(video)
    assert s.shape == (6, 48, 64) and s.dtype == np.float32
    assert np.allclose(s.mean(axis=(1, 2)), 40 + 20 * np.arange(6), atol=3)
    assert io.load_stack(video, dtype=None).dtype == np.uint8
    assert io.load_stack(video, frames=[2, 5], crop=[0, 10, 0, 20]).shape == (3, 10, 20)


def test_load_stack_refuses_oversize_request_before_reading(video, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("size guard must fire before any frame is decoded")

    monkeypatch.setattr(cv2, "VideoCapture", boom)
    with pytest.raises(MemoryError, match="would allocate"):
        io.load_stack(video, max_bytes=1000)          # 6*48*64*4 = 73,728 B
    with pytest.raises(MemoryError):
        io.load_clip({"source_path": str(video), "frames": "all", "crop": "full"}, max_bytes=1000)


def test_load_stack_peak_memory_is_output_plus_one_frame(tmp_path):
    a = np.random.default_rng(0).integers(0, 255, size=(20, 256, 256), dtype=np.uint8)
    np.save(tmp_path / "a.npy", a)
    out, peak = _peak_alloc(lambda: io.load_stack(tmp_path / "a.npy"))   # float32 result
    assert out.nbytes == 20 * 256 * 256 * 4
    frame_f32 = 256 * 256 * 4
    assert peak < out.nbytes + 4 * frame_f32   # output + a few frame temporaries; list-of-frames + np.stack would be ~2x out


def test_stack_stats_matches_numpy_and_streams(tmp_path):
    a = np.random.default_rng(1).integers(0, 255, size=(41, 128, 128), dtype=np.uint8)   # 41: not a multiple of the chunk
    np.save(tmp_path / "a.npy", a)
    st, peak = _peak_alloc(lambda: io.stack_stats(tmp_path / "a.npy", chunk_frames=4))
    assert (st["min"], st["max"]) == (a.min(), a.max())
    assert st["mean"] == pytest.approx(a.mean(dtype=np.float64), rel=1e-12)
    assert st["std"] == pytest.approx(a.std(dtype=np.float64), rel=1e-9)
    assert peak < 0.25 * a.size * 8    # far below the float64 copy of the whole stack that .std(dtype=float64) makes
    assert st["shape"] == [41, 128, 128] and st["dtype"] == "uint8"


def test_decode_video_to_npy_roundtrip_and_atomic(tmp_path, video, monkeypatch):
    out = tmp_path / "d" / "v.npy"
    info = io.decode_video_to_npy(video, out)
    assert info["shape"] == [6, 48, 64] and info["frames_with_nonidentical_channels"] == 0
    m = io.open_stack(out)
    assert isinstance(m, np.memmap) and m.dtype == np.uint8
    assert all(np.array_equal(m[i], f) for i, f in io.iter_frames(video))
    assert not list(out.parent.glob("*.partial"))

    # A decode that dies midway leaves nothing under the final name or the .partial name.
    def dies(self, start=0, stop=None):
        for i in range(3):
            yield i, np.zeros((48, 64), np.uint8)
        raise RuntimeError("decoder crashed")

    monkeypatch.setattr(io.VideoStack, "iter_decoded", dies)
    bad = tmp_path / "d" / "bad.npy"
    with pytest.raises(RuntimeError):
        io.decode_video_to_npy(video, bad)
    assert not bad.exists() and not list(bad.parent.glob("bad*.partial"))


def test_decode_video_to_npy_frame_range_and_crop(tmp_path, video):
    out = tmp_path / "r.npy"
    io.decode_video_to_npy(video, out, frames=[1, 4], crop=[2, 12, 3, 23])
    assert io.open_stack(out).shape == (3, 10, 20)


def test_sidecar_records_provenance(tmp_path):
    src = tmp_path / "in.bin"
    src.write_bytes(b"abc")
    out = tmp_path / "out.tif"
    side = io.write_sidecar(out, {"k": np.float32(1.5), "arr": np.arange(3)}, [src], extra={"note": "x"})
    assert side.name == "out.tif.json"
    d = json.loads(side.read_text())
    assert d["config"] == {"k": 1.5, "arr": [0, 1, 2]}
    assert d["inputs"][0]["size_bytes"] == 3
    assert set(d["git"]) == {"commit", "code_dirty"} and d["note"] == "x"
    assert "created_utc" in d


def test_meta_unknowns_are_none_and_required_fails_loudly(tmp_path):
    m = tmp_path / "meta.yaml"
    m.write_text(yaml.safe_dump({"nm_per_px": None, "s_per_frame": 2.0}))
    meta = io.load_meta(m)
    assert meta["nm_per_px"] is None
    io.require_meta(meta, "s_per_frame")
    with pytest.raises(ValueError, match="nm_per_px"):
        io.require_meta(meta, "nm_per_px", "s_per_frame")


def test_memory_helpers_and_guard_trips():
    mi = memory.meminfo()
    assert 0 < mi["available"] <= mi["total"]
    assert memory.rss_mib() > 0 and memory.peak_rss_mib() >= memory.rss_mib() * 0.5
    with memory.MemoryGuard(min_available_gib=1e6, interval_s=0.02):   # impossible floor: must trip
        with pytest.raises(KeyboardInterrupt):
            for _ in range(250):
                time.sleep(0.02)
    ok = memory.MemoryGuard(min_available_gib=0.0, interval_s=0.02)
    with ok:
        time.sleep(0.1)
    assert not ok.tripped and "not tripped" in ok.summary()
