"""Stage 1b (M2), step 3: artifact rejection on segmented regions.

Rejected regions are not dropped silently: each gets a `reject_reason` (all reasons that apply, joined with "|")
and stays in the detection table, so the checkpoint overlays can draw them and the counts per reason can be
reported. Reasons:

  outside_valid  centroid lies in the margin that stage 0 reflect-padded (not real image)
  too_small      area < `min_area_px`                          (segment.min_area_px)
  too_large      area > `max_area_px`                          (not a compact defect)
  band           elongation > `max_elongation` AND major axis > `max_len_px`
                 (bend contours and thickness fringes are extended bands; defects are compact)
  low_snr        peak z < `min_snr`

Thresholds are the PLAN.md starting guesses; they are not tuned on ground truth (M3). Setting `max_area_px` to None switches
`too_large` off, and setting `max_elongation` or `max_len_px` to None switches `band` off (the POC does this: no limit on the
shape or extent of an outline); the keys must still be present.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REASONS = ("outside_valid", "too_small", "too_large", "band", "low_snr")


def rejection_reasons(tab: pd.DataFrame, fcfg: dict, shape: tuple[int, int], valid=None, min_area_px: float | None = None) -> pd.Series:
    """Per-region reject string ("" = kept) for a `segment.region_features` table. `valid` is a (slice, slice)
    pair in pixels (or None); `min_area_px` defaults to `fcfg["min_area_px"]` and is passed from `segment.min_area_px`
    by the caller."""
    if tab.empty:
        return pd.Series([], dtype=object)
    min_area = fcfg.get("min_area_px", 0) if min_area_px is None else min_area_px
    max_area, max_elong, max_len = fcfg["max_area_px"], fcfg["max_elongation"], fcfg["max_len_px"]
    never = pd.Series(False, index=tab.index)
    hit = {
        "too_small": tab["area"] < min_area,
        "too_large": never if max_area is None else tab["area"] > max_area,
        "band": never if max_elong is None or max_len is None else (tab["elongation"] > max_elong) & (tab["major"] > max_len),
        "low_snr": tab["depth"] < fcfg["min_snr"],
    }
    if valid is not None:
        (y0, y1), (x0, x1) = ((s.start or 0, s.stop if s.stop is not None else shape[i]) for i, s in enumerate(valid))
        hit["outside_valid"] = ~((tab["y"] >= y0) & (tab["y"] < y1) & (tab["x"] >= x0) & (tab["x"] < x1))
    else:
        hit["outside_valid"] = pd.Series(False, index=tab.index)
    flags = [hit[r].to_numpy() for r in REASONS]
    return pd.Series(["|".join(r for r, m in zip(REASONS, row) if m) for row in zip(*flags)], index=tab.index, dtype=object)


def reason_counts(tab: pd.DataFrame) -> dict[str, int]:
    """How many regions each reason applies to (a region with two reasons counts once for each)."""
    rej = tab.loc[~tab["kept"], "reject_reason"]
    return {r: int(rej.str.contains(r, regex=False).sum()) for r in REASONS}
