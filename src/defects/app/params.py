"""Every tunable parameter of the POC pipeline, in one table: what the app's parameter panel is built from.

A `Param` says where the value lives in the config (`key`, a dotted path), how to edit it (kind, range, unit), what it does in plain
words (`help`, shown as the tooltip), which stage has to be rerun when it changes (`stage`) and whether the live preview reacts to
it (`live`). `default` is what the pipeline uses when a config file does not have the key (an older file), so it is the value the
stage code falls back to, not a new opinion; the values a project actually uses are the ones in its config file.

tests/test_app_params.py checks that every key of configs/poc.yaml is in this table (or in `NOT_EDITABLE`), so a parameter added to
the config cannot be forgotten here.

Not in the table, because it is not a free parameter: the S3 cost of leaving a region unlinked (`UNLINK`, tied to the cost scale, so that
leaving two regions unlinked always costs more than any candidate link). It is a constant in the stage module.
"""

from __future__ import annotations

from dataclasses import dataclass

# ST = stabilization of the raw video (scripts/run_stabilize.py), which runs before the POC stages.
STAGES = ["ST", "S0", "S1", "S2", "S3", "S4"]
STAGE_NAMES = {"ST": "stabilize", "S0": "crop", "S1": "boundary", "S2": "outlines", "S3": "tracks", "S4": "track table"}

# keys of configs/poc.yaml that the panel does not edit: identity and location of the project, set when it is created
NOT_EDITABLE = {"clip_id", "paths.data_root"}
# sections of configs/poc.yaml that belong to an analysis run on top of the pipeline, not to a stage the app runs (STABILITY_PLAN.md)
NOT_EDITABLE_SECTIONS = {"stability"}


@dataclass(frozen=True)
class Param:
    key: str
    label: str
    kind: str                       # float | int | bool | choice | optional | floats | intpair | path
    default: object
    help: str
    group: str
    stage: str
    lo: float | None = None
    hi: float | None = None
    step: float | None = None
    decimals: int = 2
    unit: str = ""
    choices: tuple = ()
    integer: bool = False           # kind "optional": the value is an int, not a float
    live: bool = False
    advanced: bool = False


def _p(key, label, kind, default, help, group, stage, **kw) -> Param:
    return Param(key, label, kind, default, help, group, stage, **kw)


G_REGION, G_STAB, G_BOUND = "Video and region", "Stabilization (raw video)", "Grain boundary"
G_SCORE, G_SMALL, G_SPOTS, G_SHAPE, G_BRIGHT = ("Detection: blur and score", "Detection: small-spot pass", "Detection: finding spots",
                                                "Detection: outline and size", "Detection: brightness cut")
G_TRACK, G_RUN = "Tracking", "Run settings"
GROUPS = [G_REGION, G_STAB, G_BOUND, G_SCORE, G_SMALL, G_SPOTS, G_SHAPE, G_BRIGHT, G_TRACK, G_RUN]

PARAMS: list[Param] = [
    # ---------------------------------------------------------------- video and region
    _p("roi.y0", "Top row", "int", 0, "First row of the analysed box, in pixels of the stabilized frame. Rows from here down to the bottom row are analysed "
       "(the bottom row itself is not).", G_REGION, "S0", lo=0, hi=8192, unit="px", live=True),
    _p("roi.y1", "Bottom row", "int", 512, "End of the analysed box (exclusive). Must stay inside the part of the frame that stabilization "
       "never had to fill in (the shaded margin on the ROI tab).", G_REGION, "S0", lo=1, hi=8192, unit="px", live=True),
    _p("roi.x0", "Left column", "int", 0, "First column of the analysed box.", G_REGION, "S0", lo=0, hi=8192, unit="px", live=True),
    _p("roi.x1", "Right column", "int", 512, "End of the analysed box (exclusive).", G_REGION, "S0", lo=1, hi=8192, unit="px", live=True),
    _p("roi.t0", "First frame", "int", 0, "First video frame that is analysed. The first frames after stabilization can carry a start-up "
       "wobble; this project starts at frame 8 for that reason.", G_REGION, "S0", lo=0, hi=100000, unit="frame", live=True),
    _p("roi.t1", "End frame", "int", 100, "Frame where the analysis stops (exclusive).", G_REGION, "S0", lo=1, hi=100000, unit="frame", live=True),
    _p("units.nm_per_px", "Nanometres per pixel", "float", 1.0, "Pixel size. Unknown for this clip, so 1.0 is a placeholder and 'nm' in the "
       "tables really means pixels. Labels only: nothing is detected differently.", G_REGION, "S0", lo=0.001, hi=1000, decimals=4, unit="nm"),
    _p("units.s_per_frame", "Seconds per frame", "float", 1.0, "Time between frames. Unknown for this clip (the AVI's 7 fps is only its playback "
       "speed), so 1.0 is a placeholder and 'seconds' really means frames. Labels only.", G_REGION, "S0", lo=0.0001, hi=1000, decimals=4, unit="s"),
    _p("s0.residual_blocks", "Drift-check grid", "intpair", [2, 2], "The cropped frames are cut into this many rows x columns of blocks and each "
       "block's leftover drift is measured, to see whether the motion is the same everywhere (a rigid shift cannot fix it if not).",
       G_REGION, "S0", lo=1, hi=8, advanced=True),

    # ---------------------------------------------------------------- stabilization
    _p("source.video", "Raw video file", "path", "", "The raw AVI. Only needed to run stabilization; the analysis itself starts from the "
       "stabilized stack that stabilization writes.", G_STAB, "ST"),
    _p("source.frame_start", "First frame to stabilize", "int", 0, "Stabilize only from this frame on (to test on a short piece).",
       G_STAB, "ST", lo=0, hi=1000000, unit="frame"),
    _p("source.frame_end", "End frame to stabilize", "optional", None, "Stop before this frame. Empty = to the end of the video.",
       G_STAB, "ST", lo=1, hi=1000000, integer=True, unit="frame"),
    _p("stabilize.reference", "Reference frame", "int", 0, "Every frame is slid so that it lines up with this one.", G_STAB, "ST", lo=0, hi=1000000,
       unit="frame"),
    _p("stabilize.reference_mode", "Reference mode", "choice", "fixed", "fixed: compare each frame with the reference frame (no error builds up, "
       "but late frames look less like it). sequential: compare each frame with the one before and add the steps up (always similar "
       "pictures, but small errors accumulate).", G_STAB, "ST", choices=("fixed", "sequential")),
    _p("stabilize.smooth", "Smooth the shifts", "bool", True, "Smooth the measured shifts over time. Real drift is slow, so this removes "
       "frame-to-frame measurement noise.", G_STAB, "ST"),
    _p("stabilize.smooth_window", "Smoothing window", "int", 31, "How many frames the shift smoothing looks at (odd number, larger than 3). "
       "Longer = steadier, but a quick real jolt gets blurred.", G_STAB, "ST", lo=5, hi=301, step=2, unit="frames"),
    _p("stabilize.upsample_factor", "Sub-pixel precision", "int", 20, "Shifts are measured to 1/this of a pixel (20 = 0.05 px).",
       G_STAB, "ST", lo=1, hi=200),
    _p("stabilize.residual_blocks", "Residual-check grid", "intpair", [3, 3], "Grid of blocks used to check that the leftover motion is the same "
       "everywhere in the frame.", G_STAB, "ST", lo=1, hi=8, advanced=True),
    _p("stabilize.cross_check", "Cross-check other mode", "bool", True, "Also estimate the other reference mode and report how far apart the two "
       "trajectories are (slower; a sanity check only).", G_STAB, "ST", advanced=True),

    # ---------------------------------------------------------------- grain boundary
    _p("ignore.gb_width_px", "Ignored band width", "float", 10.0, "Total width of the strip around each drawn boundary that is left out of "
       "the analysis (half on each side). Defects are hard to see near a boundary.", G_BOUND, "S1", lo=0, hi=200, step=1, decimals=1,
       unit="px", live=True),
    _p("ignore.mean_frames", "Frames in the boundary picture", "int", 50, "The picture you draw the boundary on is the average of this many "
       "first frames: averaging blurs the moving defects away and leaves the static boundary.", G_BOUND, "S1", lo=1, hi=1000, unit="frames"),

    # ---------------------------------------------------------------- detection: blur and score
    _p("detect.bg_sigma_px", "Blur size, big-spot pass", "float", 30.0, "Width of the Gaussian blur that is subtracted from the frame to remove slow "
       "brightness changes. It is the standard deviation of the blur, so it reaches about twice this far. Big = only slow gradients are "
       "removed and big dark features survive; small = even mid-sized features get flattened away. Rule of thumb: about 10x a defect's radius.",
       G_SCORE, "S2", lo=2, hi=100, step=1, decimals=1, unit="px", live=True),
    _p("detect.denoise_sigma_px", "Smoothing after subtraction, big pass", "float", 1.0, "A second, small blur applied after the subtraction "
       "(blurred - raw) to average out pixel noise before scoring. 0 = off.", G_SCORE, "S2", lo=0, hi=5, step=0.1, decimals=2, unit="px", live=True),
    _p("detect.background", "Background estimate", "choice", "gaussian", "gaussian: the blur above. poly: a smooth polynomial surface. none: subtract "
       "only the frame's average (nothing is flattened except by the local level below).", G_SCORE, "S2", choices=("gaussian", "poly", "none"),
       live=True, advanced=True),
    _p("detect.poly_order", "Polynomial order", "int", 2, "Order of the polynomial surface (only when the background estimate is 'poly').",
       G_SCORE, "S2", lo=1, hi=6, live=True, advanced=True),
    _p("detect.local_radius_px", "Local-statistics radius", "float", 16.0, "The score is (darkness - local level) / local bumpiness, both taken over a "
       "circle of this radius around each pixel. Small = adapts to nearby texture, but a defect cluster can hide itself; large = steadier.",
       G_SCORE, "S2", lo=3, hi=64, step=1, decimals=1, unit="px", live=True),
    _p("detect.local_stride_px", "Local-statistics grid step", "int", 4, "The local level and bumpiness are computed every this many pixels and "
       "interpolated in between. 1 = exact but slow.", G_SCORE, "S2", lo=1, hi=16, unit="px", live=True, advanced=True),
    _p("detect.local_sigma_floor_frac", "Bumpiness floor", "float", 0.25, "Local bumpiness is never allowed below this fraction of the frame's median "
       "bumpiness, so a very flat patch cannot turn a faint smudge into a huge score.", G_SCORE, "S2", lo=0.01, hi=1, step=0.05, decimals=2,
       live=True, advanced=True),
    _p("detect.threshold_snr", "Detection cutoff", "float", 3.0, "A spot is kept when its darkness is at least this many 'local bumpinesses' above the "
       "local level. Lower finds fainter defects and more false alarms (watch the mirror ratio); higher is stricter.", G_SCORE, "S2",
       lo=0.5, hi=10, step=0.1, decimals=2, unit="x", live=True),
    _p("detect.seed_depth_frac", "Weakest spot outlined", "float", 0.75, "Candidate spots weaker than this fraction of the cutoff are not outlined at all. "
       "Between that and the cutoff they are outlined and rejected as 'low_snr', so near misses can be inspected.", G_SCORE, "S2",
       lo=0.1, hi=1, step=0.05, decimals=2, live=True, advanced=True),

    # ---------------------------------------------------------------- detection: small-spot pass
    _p("detect.small.bg_sigma_px", "Blur size, small-spot pass", "float", 8.0, "The second pass uses a smaller subtraction blur, which also removes "
       "mid-size texture, so defects a few pixels across stand out. Big features are partly flattened away here, which is why the big-spot pass exists.",
       G_SMALL, "S2", lo=1, hi=60, step=0.5, decimals=1, unit="px", live=True),
    _p("detect.small.denoise_sigma_px", "Smoothing after subtraction, small pass", "float", 0.7, "Second, small blur for the small-spot pass. 0 = off.",
       G_SMALL, "S2", lo=0, hi=5, step=0.1, decimals=2, unit="px", live=True),
    _p("detect.small.max_sigma", "Largest spot scale, small pass", "float", 4.0, "Largest spot size the small pass looks for (as a Gaussian blob "
       "sigma; a blob is about 2.8 sigma across).", G_SMALL, "S2", lo=1, hi=15, step=0.5, decimals=1, unit="px", live=True),

    # ---------------------------------------------------------------- detection: finding spots
    _p("detect.min_sigma", "Smallest spot scale", "float", 1.0, "Smallest spot size the blob finder looks for (Gaussian sigma; a blob is about 2.8 "
       "sigma across).", G_SPOTS, "S2", lo=0.5, hi=6, step=0.5, decimals=1, unit="px", live=True),
    _p("detect.max_sigma", "Largest spot scale", "float", 6.0, "Largest spot size the blob finder looks for in the big-spot pass.", G_SPOTS, "S2",
       lo=1, hi=30, step=0.5, decimals=1, unit="px", live=True),
    _p("detect.num_sigma", "Scales tried", "int", 10, "How many spot sizes between smallest and largest are tried.", G_SPOTS, "S2", lo=2, hi=40,
       live=True, advanced=True),
    _p("detect.log_overlap", "Blob overlap limit", "float", 0.5, "Two blobs overlapping more than this share are treated as one (the smaller is dropped).",
       G_SPOTS, "S2", lo=0, hi=1, step=0.05, decimals=2, live=True, advanced=True),
    _p("detect.min_distance_px", "Minimum peak spacing", "int", 2, "Local brightness peaks closer together than this count as one candidate.",
       G_SPOTS, "S2", lo=1, hi=15, unit="px", live=True, advanced=True),
    _p("detect.merge_radius_px", "Same-candidate radius", "int", 2, "A local peak this close to a blob-finder hit is the same candidate.",
       G_SPOTS, "S2", lo=0, hi=15, unit="px", live=True, advanced=True),
    _p("detect.snap_radius_px", "Snap radius", "int", 2, "Each candidate moves uphill to the strongest score within this radius, so two hits on "
       "one blob do not become two defects.", G_SPOTS, "S2", lo=0, hi=10, unit="px", live=True, advanced=True),

    # ---------------------------------------------------------------- detection: outline and size
    _p("detect.half_depth", "Outline depth", "float", 0.5, "Each outline is drawn where the score falls to this fraction of the spot's peak. "
       "0.5 = half height (so the outline hugs the dark core); lower = looser outlines.", G_SHAPE, "S2", lo=0.1, hi=0.9, step=0.05, decimals=2, live=True),
    _p("detect.min_area_px", "Smallest outline", "int", 6, "Outlines smaller than this many pixels are dropped.", G_SHAPE, "S2", lo=1, hi=500,
       unit="px²", live=True),
    _p("detect.max_area_px", "Largest outline", "optional", None, "Outlines larger than this many pixels are dropped. Empty = no limit.", G_SHAPE,
       "S2", lo=1, hi=1000000, integer=True, unit="px²", live=True),
    _p("detect.max_elongation", "Longest/narrowest ratio", "optional", None, "Outlines that are more elongated than this (long axis / short axis) AND "
       "longer than the length limit below are dropped as bend-contour bands. Empty = no limit.", G_SHAPE, "S2", lo=1, hi=50, decimals=1,
       live=True),
    _p("detect.max_len_px", "Length limit for the band test", "float", 60.0, "Only used when the elongation limit above is set: a band must also be longer "
       "than this.", G_SHAPE, "S2", lo=1, hi=1000, decimals=0, unit="px", live=True, advanced=True),

    # ---------------------------------------------------------------- detection: brightness cut
    _p("detect.bright_min_gl", "Dimmest area analysed", "float", 100.0, "Outlines in parts of the foil whose average brightness is below this (gray "
       "levels, 0-255) are dropped as 'dim': the mirror test shows detections there are mostly texture. 0 switches the cut off.", G_BRIGHT, "S2",
       lo=0, hi=255, step=5, decimals=0, unit="gl", live=True),
    _p("detect.reliable_min_gl", "Reliable-brightness mark", "float", 120.0, "Outlines above this background brightness are labelled 'bright', between "
       "the two marks 'marginal'. Used to separate results by how trustworthy the area is.", G_BRIGHT, "S2", lo=0, hi=255, step=5, decimals=0,
       unit="gl", live=True),

    # ---------------------------------------------------------------- tracking
    _p("track.iou_min", "Minimum overlap to link", "float", 0.1, "Two outlines in neighbouring frames are candidates for the same defect when their "
       "overlap (intersection / union) is at least this. Below it the centroid distance is used instead.", G_TRACK, "S3", lo=0, hi=1, step=0.05,
       decimals=2),
    _p("track.search_range_px", "Search range", "float", 5.0, "A defect can move at most this far between two frames (centroid fallback when "
       "outlines do not overlap).", G_TRACK, "S3", lo=0, hi=60, step=0.5, decimals=1, unit="px"),
    _p("track.max_gap", "Gap closing", "int", 3, "A track may skip up to this many frames (a defect that blinks out) and be reconnected.", G_TRACK,
       "S3", lo=0, hi=15, unit="frames"),
    _p("track.k_persist", "Frames to confirm a merge or split", "int", 3, "A merge or split is only counted when the new arrangement lasts at least "
       "this many detections on each side, which filters out one-frame flicker.", G_TRACK, "S3", lo=1, hi=15, unit="frames"),
    _p("track.event_overlap_min", "Overlap for merge/split", "float", 0.5, "Outlines at neighbouring frames are joined in the merge/split graph when the "
       "smaller one is at least this fraction inside the other.", G_TRACK, "S3", lo=0.05, hi=1, step=0.05, decimals=2),
    _p("features.min_len", "Shortest track coloured", "int", 10, "Tracks that last at least this many frames get a colour of their own in the overlay "
       "(shorter ones are grey) and are the ones the spot check samples.", G_TRACK, "S3", lo=2, hi=500, unit="frames"),

    # ---------------------------------------------------------------- run settings
    _p("memory.min_available_gib", "Memory guard", "float", 2.0, "A stage is interrupted if free system memory drops below this (GiB), instead of the "
       "machine swapping.", G_RUN, "S0", lo=0, hi=64, step=0.5, decimals=1, unit="GiB", advanced=True),
]

BY_KEY = {p.key: p for p in PARAMS}
assert len(BY_KEY) == len(PARAMS), "duplicate parameter key"
assert all(p.group in GROUPS and p.stage in STAGES for p in PARAMS)
LIVE_KEYS = frozenset(p.key for p in PARAMS if p.live)


def leaves(d: dict, prefix: str = "") -> list[str]:
    """Dotted paths of the leaves of a nested config. A list or a null is a leaf, so `s0.residual_blocks` is one key."""
    out = []
    for k, v in d.items():
        path = f"{prefix}.{k}" if prefix else k
        out += leaves(v, path) if isinstance(v, dict) else [path]
    return out


def uncovered(cfg: dict) -> list[str]:
    """Leaves of `cfg` that are neither a registered parameter nor listed as not editable."""
    return [k for k in leaves(cfg) if k not in BY_KEY and k not in NOT_EDITABLE and k.split(".")[0] not in NOT_EDITABLE_SECTIONS]


def problems(cfg: dict) -> list[tuple[str, str]]:
    """(level, message) for settings that cannot work ("error") or are probably not meant ("warning")."""
    from .appcfg import get

    g = lambda k: get(cfg, k)
    out = []
    if g("roi.y0") >= g("roi.y1") or g("roi.x0") >= g("roi.x1"):
        out.append(("error", "the analysed box is empty: the top row must be above the bottom row and the left column left of the right one"))
    if g("roi.t0") >= g("roi.t1"):
        out.append(("error", "the frame range is empty: the first frame must come before the end frame"))
    if g("stabilize.smooth") and (g("stabilize.smooth_window") % 2 == 0 or g("stabilize.smooth_window") <= 3):
        out.append(("error", "the smoothing window must be an odd number larger than 3"))
    if g("detect.small.bg_sigma_px") >= g("detect.bg_sigma_px"):
        out.append(("warning", "the small-spot blur is not smaller than the big-spot blur, so the two passes find nearly the same things"))
    if g("detect.reliable_min_gl") < g("detect.bright_min_gl"):
        out.append(("warning", "the reliable-brightness mark is below the dimmest-area cut, so no outline can be 'marginal'"))
    if g("detect.min_sigma") >= g("detect.max_sigma"):
        out.append(("error", "the smallest spot scale must be below the largest"))
    return out
