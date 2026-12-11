"""Video I/O for TEM stabilization. Reads MP4/AVI (or any OpenCV-readable container)
into a stack of float32 grayscale frames, and writes stabilized results back out."""

from pathlib import Path

import cv2
import numpy as np


def read_video(path: str) -> tuple[np.ndarray, float]:
    """Load a video as a (N, H, W) float32 grayscale stack, plus its fps."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame.ndim == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        frames.append(frame.astype(np.float32))
    cap.release()

    if not frames:
        raise ValueError(f"No frames read from: {path}")

    return np.stack(frames, axis=0), fps


def write_video(path: str, frames: np.ndarray, fps: float) -> None:
    """Write a (N, H, W) float32 or uint8 stack out as an 8-bit grayscale video."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (w, h), isColor=False)
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {path}")

    for frame in frames:
        frame_u8 = np.clip(frame, 0, 255).astype(np.uint8)
        writer.write(frame_u8)
    writer.release()
