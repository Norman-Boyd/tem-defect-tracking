"""Colours shared by the track overlay video (scripts/make_poc_video.py) and the app's track viewer, so the two never disagree.

A track that spans at least `features.min_len` frames gets a colour of its own (hue stepped by the golden ratio, so neighbouring ids
differ); a shorter one is grey. Merge rings are green, split rings red. Colours are RGB here; the video script converts to BGR for OpenCV.
"""

from __future__ import annotations

import colorsys

import pandas as pd

GOLDEN = 0.61803398875
SHORT_RGB = (150, 150, 150)
MERGE_RGB, SPLIT_RGB = (0, 200, 60), (230, 0, 0)
EVENT_FRAMES = 10                                  # a ring is drawn this many frames after an accepted event


def track_rgb(track_id: int) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((track_id * GOLDEN) % 1.0, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def track_colours(nodes: pd.DataFrame, min_len: int) -> dict[int, tuple[int, int, int]]:
    """track_id -> RGB for every track in the S3 node table (grey if the track is shorter than `min_len` frames)."""
    span = nodes.groupby("track_id")["frame"].agg(lambda f: f.max() - f.min() + 1)
    return {int(t): (track_rgb(int(t)) if n >= min_len else SHORT_RGB) for t, n in span.items()}
