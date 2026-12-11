"""S3 (POC_PLAN.md): track the S2 outlines through time, with merge and split events.

A simple frame-to-frame linker. Every kept region of S2 is a node; edges are of four types:

  link   frame t -> t+1. Cost 1 - IoU of the two masks (IoU >= iou_min); a pair whose masks overlap less is still a candidate
         if the centroids are within search_range_px, at a cost between 1 - iou_min and 1 that grows with the distance (so any
         mask overlap beats any centroid-only match). Hungarian assignment (scipy linear_sum_assignment) with a "leave
         unlinked" option, so a region with no good partner starts or ends a track instead of being forced onto a bad one.
  gap    frame t -> t+g, 2 <= g <= max_gap + 1: a track end is joined to a later track start (same cost function), shortest
         gaps first, so a defect that flickers out of detection for up to max_gap frames keeps its identity.
  merge  two or more nodes at t -> one node at t+1;   split  one node at t -> two or more at t+1.

Merge and split come from the frame-to-frame overlap graph: regions at t and t+1 are joined if the smaller one is at least
event_overlap_min inside the other (containment, not IoU: a defect absorbed into a large neighbour has a small IoU with it).
Connected components with 2 regions at t and 1 at t+1 are merge candidates, 1 and 2 are split candidates; others (2 and 2, ...)
are left to the linker. A candidate becomes an event only if the state on each side of it lasts at least k_persist detections: every parent for at
least k_persist before the event, every child for at least k_persist after it, each measured on the tracks the linker built
without events and counted only up to the next candidate event on that track (a merged region that splits again two frames
later has lasted two). The plan asks only for the new state; the parents' side is added because a detector glitch that fuses
two defects for a frame or two (rejected as a short-lived merge) would otherwise reappear as a split of the fused region, and
a one-frame split inside a long merged state would reappear as a merge. A rejected candidate leaves the tracks as the
linker made them; a gap edge usually bridges the glitch.

Tracks. `track_id` identifies a chain of nodes joined by link / gap edges, so a track ends at a merge and the merged region
starts a new one, and likewise at a split. These chains are what POC_PLAN.md calls segments; merge and split edges join them.

Defect ids. Every detection carries `defect_ids`, a sorted list of defect numbers, built in frame order by one rule: a detection
with no incoming edge (nothing links to it) is a defect that appears, and gets the next unused number as a one-element list
([1], [2], ... in order of first appearance); every other detection takes the union of the lists of the detections that have an
edge into it. So a link or gap edge passes the list on unchanged, a merge gives the union of the parents' lists ([1] and [2]
merge into [1, 2]), and a split gives every child the parent's whole list ([1, 2] splits into two defects that are both
[1, 2]; nothing yet decides which child holds which id). A union, not a concatenation: a defect that splits and the two parts
merge again is [1], not [1, 1]. A defect that is lost and found again after more than `max_gap` frames has no edge to its
earlier self and so gets a new number, and so does every one-frame flicker the linker leaves unlinked. A detection can have a
link / gap edge and a split edge arriving (gap closing runs before the events are found and can join an earlier track end to a
region that then turns out to be a split child); it takes the union of both, so the list of a track can change part-way.

Reads   data/poc/<id>/S2_outlines/labels.zarr, detections.parquet
Writes  data/poc/<id>/S3_tracks/nodes.parquet    one row per kept region: the S2 columns plus node_id, track_id and defect_ids
        data/poc/<id>/S3_tracks/edges.parquet    source, target (node_id), type (link / gap / merge / split), frame (of source), dt,
                                                 cost, iou (NaN for a centroid-only match)
        data/poc/<id>/S3_tracks/events.parquet   one row per merge / split candidate: event_id, type, frame (of the new state),
                                                 parents, children (node ids), parent_tracks, child_tracks, y, x, persist (the
                                                 shortest relevant persistence, in detections), accepted, reason
        each with a .json sidecar.
node_id numbers the S2 detections in (frame, label) order; `frame` is the ROI-stack index (source frame = frame + roi.t0).
"""

from __future__ import annotations

import functools
import time

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .. import io
from . import common

BIG = 1e6
UNLINK = 0.6     # cost of leaving one region unlinked: 2 * UNLINK = 1.2 exceeds every candidate pair's cost (<= 1.0)
EDGE_COLUMNS = ["source", "target", "type", "frame", "dt", "cost", "iou"]


# ---------------------------------------------------------------- pairwise costs and assignment

def overlap_pairs(la: np.ndarray, lb: np.ndarray) -> pd.DataFrame:
    """Pixel overlap of every pair of labelled regions (a in `la`, b in `lb`): columns a, b, inter."""
    both = (la > 0) & (lb > 0)
    if not both.any():
        return pd.DataFrame({"a": np.zeros(0, np.int64), "b": np.zeros(0, np.int64), "inter": np.zeros(0, np.int64)})
    m = np.int64(lb.max()) + 1
    key = la[both].astype(np.int64) * m + lb[both].astype(np.int64)
    uniq, counts = np.unique(key, return_counts=True)
    return pd.DataFrame({"a": uniq // m, "b": uniq % m, "inter": counts})


def candidate_costs(ta: pd.DataFrame, tb: pd.DataFrame, ov: pd.DataFrame, iou_min: float, search_range_px: float) -> dict:
    """{(i, j): (cost, iou)} for positional indices i in `ta`, j in `tb` (frames t and t+g). `ta`, `tb`: label, y, x, area."""
    pos_a = {int(l): i for i, l in enumerate(ta["label"])}
    pos_b = {int(l): j for j, l in enumerate(tb["label"])}
    area_a, area_b = ta["area"].to_numpy(float), tb["area"].to_numpy(float)
    iou = {}
    for a, b, inter in zip(ov["a"], ov["b"], ov["inter"]):
        i, j = pos_a.get(int(a)), pos_b.get(int(b))
        if i is None or j is None:                       # `ta` / `tb` can be a subset (gap closing: only unmatched regions)
            continue
        iou[(i, j)] = inter / (area_a[i] + area_b[j] - inter)
    out = {k: (1.0 - v, v) for k, v in iou.items() if v >= iou_min}
    if len(ta) and len(tb):
        pa, pb = ta[["y", "x"]].to_numpy(float), tb[["y", "x"]].to_numpy(float)
        for i, js in enumerate(cKDTree(pb).query_ball_point(pa, search_range_px)):
            for j in js:
                if (i, j) not in out:
                    d = float(np.hypot(*(pa[i] - pb[j])))
                    out[(i, j)] = ((1.0 - iou_min) + iou_min * d / search_range_px, iou.get((i, j), np.nan))
    return out


def assign(costs: dict, n: int, m: int) -> list[tuple[int, int]]:
    """Min-cost one-to-one assignment of n rows to m columns over the candidate pairs in `costs`, where a row or column may
    also stay unassigned at cost UNLINK. Returns the assigned (i, j) pairs."""
    if not costs:
        return []
    c = np.full((n + m, n + m), BIG)
    for (i, j), (cost, _) in costs.items():
        c[i, j] = cost
    c[np.arange(n), m + np.arange(n)] = UNLINK
    c[n + np.arange(m), np.arange(m)] = UNLINK
    c[n:, m:] = 0.0
    rows, cols = linear_sum_assignment(c)
    return [(int(i), int(j)) for i, j in zip(rows, cols) if i < n and j < m and c[i, j] < BIG]


def _edges(pairs, costs, ta, tb, etype, dt) -> list[dict]:
    return [{"source": int(ta["node_id"].iloc[i]), "target": int(tb["node_id"].iloc[j]), "type": etype, "frame": int(ta["frame"].iloc[i]),
             "dt": dt, "cost": costs[(i, j)][0], "iou": costs[(i, j)][1]} for i, j in pairs]


# ---------------------------------------------------------------- chains and events

def chains(n_nodes: int, edges: list[dict], frames: np.ndarray) -> dict:
    """Chains of nodes joined by link / gap edges. Returns track (chain index per node), forward (nodes from here to the chain
    end, inclusive), backward (nodes from the chain start to here, inclusive). Nodes are numbered in frame order."""
    nxt = {e["source"]: e["target"] for e in edges if e["type"] in ("link", "gap")}
    has_prev = {e["target"] for e in edges if e["type"] in ("link", "gap")}
    track = np.full(n_nodes, -1, np.int64)
    forward, backward = np.zeros(n_nodes, np.int64), np.zeros(n_nodes, np.int64)
    k = 0
    for start in range(n_nodes):
        if start in has_prev:
            continue
        path = [start]
        while path[-1] in nxt:
            path.append(nxt[path[-1]])
        for r, node in enumerate(path):
            track[node], backward[node], forward[node] = k, r + 1, len(path) - r
        k += 1
    return {"track": track, "forward": forward, "backward": backward, "n_tracks": k}


def defect_ids(n_nodes: int, edges: list[dict]) -> list[list[int]]:
    """The defect-id list of every node (see the module docstring): [next unused number] where no edge arrives, otherwise the
    sorted union of the lists at the sources of the edges that arrive. Nodes are numbered in frame order and every edge points
    to a later frame, so each source is done before its target."""
    sources: list[list[int]] = [[] for _ in range(n_nodes)]
    for e in edges:
        if not e["source"] < e["target"]:
            raise ValueError(f"edge {e['source']} -> {e['target']} does not point to a later node; nodes must be numbered in frame order")
        sources[e["target"]].append(e["source"])
    ids: list[list[int]] = []
    used = 0
    for node in range(n_nodes):
        if sources[node]:
            ids.append(sorted(set().union(*(ids[s] for s in sources[node]))))
        else:
            used += 1
            ids.append([used])
    return ids


def event_candidates(ta: pd.DataFrame, tb: pd.DataFrame, ov: pd.DataFrame, overlap_min: float) -> list[dict]:
    """Merge / split candidates between two consecutive frames: components of the containment graph with 2 regions at t and 1
    at t+1 (merge) or 1 and 2 (split). Returns dicts with type, parents, children (node ids)."""
    if ov.empty:
        return []
    pos_a = {int(l): i for i, l in enumerate(ta["label"])}
    pos_b = {int(l): j for j, l in enumerate(tb["label"])}
    area_a, area_b = ta["area"].to_numpy(float), tb["area"].to_numpy(float)
    ai = np.array([pos_a[int(a)] for a in ov["a"]])
    bj = np.array([pos_b[int(b)] for b in ov["b"]])
    contained = ov["inter"].to_numpy(float) / np.minimum(area_a[ai], area_b[bj]) >= overlap_min
    if not contained.any():
        return []
    n = len(ta) + len(tb)
    g = coo_matrix((np.ones(int(contained.sum())), (ai[contained], len(ta) + bj[contained])), shape=(n, n))
    _, comp = connected_components(g, directed=False)
    out = []
    for c in np.unique(comp[np.concatenate([ai[contained], len(ta) + bj[contained]])]):
        members = np.flatnonzero(comp == c)
        pa, cb = members[members < len(ta)], members[members >= len(ta)] - len(ta)
        if len(pa) >= 2 and len(cb) == 1:
            kind = "merge"
        elif len(pa) == 1 and len(cb) >= 2:
            kind = "split"
        else:
            continue
        out.append({"type": kind, "parents": [int(ta["node_id"].iloc[i]) for i in pa], "children": [int(tb["node_id"].iloc[j]) for j in cb]})
    return out


def state_length(node: int, step: dict, stop: set) -> int:
    """Detections from `node` along the linker's chain (`step`: node -> next, or node -> previous) up to and including the first
    node in `stop`, or to the end of the chain."""
    n = 1
    while node not in stop and node in step:
        node = step[node]
        n += 1
    return n


def persistence(event: dict, nxt: dict, prv: dict, parents_any: set, children_any: set) -> int:
    """Shortest state around the event, in detections: parents back to where they became a child of some candidate event (or
    the chain start), children forward to where they become a parent of some candidate event (or the chain end)."""
    back = [state_length(p, prv, children_any) for p in event["parents"]]
    fwd = [state_length(c, nxt, parents_any) for c in event["children"]]
    return int(min(back + fwd))


# ---------------------------------------------------------------- the tracker

def track(get_labels, det: pd.DataFrame, n_frames: int, tcfg: dict) -> dict:
    """Build the track graph. `get_labels(t)` returns the label image of frame t; `det` is S2's detections table.
    Returns {"nodes", "edges", "events"} DataFrames (see the module docstring)."""
    det = det.sort_values(["frame", "label"]).reset_index(drop=True)
    det["node_id"] = np.arange(len(det))
    by_frame = {int(f): g.reset_index(drop=True) for f, g in det.groupby("frame")}
    empty = det.iloc[:0]
    get = functools.lru_cache(maxsize=2 * (tcfg["max_gap"] + 2))(lambda t: np.asarray(get_labels(t)))
    iou_min, rng = tcfg["iou_min"], tcfg["search_range_px"]

    edges: list[dict] = []
    for t in range(n_frames - 1):                                   # link
        ta, tb = by_frame.get(t, empty), by_frame.get(t + 1, empty)
        if len(ta) and len(tb):
            costs = candidate_costs(ta, tb, overlap_pairs(get(t), get(t + 1)), iou_min, rng)
            edges += _edges(assign(costs, len(ta), len(tb)), costs, ta, tb, "link", 1)

    has_out, has_in = {e["source"] for e in edges}, {e["target"] for e in edges}
    for g in range(2, tcfg["max_gap"] + 2):                         # gap closing, shortest gaps first
        for t in range(n_frames - g):
            ta, tb = by_frame.get(t, empty), by_frame.get(t + g, empty)
            ta, tb = ta[~ta["node_id"].isin(has_out)].reset_index(drop=True), tb[~tb["node_id"].isin(has_in)].reset_index(drop=True)
            if len(ta) and len(tb):
                costs = candidate_costs(ta, tb, overlap_pairs(get(t), get(t + g)), iou_min, rng)
                found = assign(costs, len(ta), len(tb))
                new = _edges(found, costs, ta, tb, "gap", g)
                edges += new
                has_out |= {e["source"] for e in new}
                has_in |= {e["target"] for e in new}

    frames = det["frame"].to_numpy()
    nxt = {e["source"]: e["target"] for e in edges if e["type"] in ("link", "gap")}      # the linker's chains, before any event
    prv = {t: s for s, t in nxt.items()}
    events = []
    for t in range(n_frames - 1):
        ta, tb = by_frame.get(t, empty), by_frame.get(t + 1, empty)
        if len(ta) < 1 or len(tb) < 1:
            continue
        for ev in event_candidates(ta, tb, overlap_pairs(get(t), get(t + 1)), tcfg["event_overlap_min"]):
            ev["frame"] = t + 1
            events.append(ev)
    parents_any = {p for ev in events for p in ev["parents"]}
    children_any = {c for ev in events for c in ev["children"]}
    for ev in events:
        ev["persist"] = persistence(ev, nxt, prv, parents_any, children_any)
        ev["accepted"] = ev["persist"] >= tcfg["k_persist"]
        ev["reason"] = "" if ev["accepted"] else "short_lived"

    drop = set()
    for ev in events:
        if not ev["accepted"]:
            continue
        pairs = {(p, c) for p in ev["parents"] for c in ev["children"]}
        drop |= pairs
        edges += [{"source": p, "target": c, "type": ev["type"], "frame": ev["frame"] - 1, "dt": 1, "cost": np.nan, "iou": np.nan}
                  for p, c in sorted(pairs)]
    edges = [e for e in edges if not (e["type"] == "link" and (e["source"], e["target"]) in drop)]
    edges.sort(key=lambda e: (e["frame"], e["source"], e["target"]))

    final = chains(len(det), edges, frames)
    nodes = det.copy()
    nodes["track_id"] = final["track"] + 1                          # 1-based, so 0 can stay "no track" in label images
    nodes["defect_ids"] = pd.Series(defect_ids(len(det), edges), index=nodes.index, dtype=object)
    ev_df = pd.DataFrame(events, columns=["type", "frame", "parents", "children", "persist", "accepted", "reason"])
    if len(ev_df):
        yx = det[["y", "x"]].to_numpy()
        ev_df["y"] = [float(yx[e["parents"] + e["children"], 0].mean()) for e in events]
        ev_df["x"] = [float(yx[e["parents"] + e["children"], 1].mean()) for e in events]
        ev_df["parent_tracks"] = [sorted({int(final["track"][p]) + 1 for p in e["parents"]}) for e in events]
        ev_df["child_tracks"] = [sorted({int(final["track"][c]) + 1 for c in e["children"]}) for e in events]
        ev_df.insert(0, "event_id", np.arange(len(ev_df)))
    else:
        ev_df = ev_df.assign(event_id=pd.Series(dtype=np.int64), y=pd.Series(dtype=float), x=pd.Series(dtype=float),
                             parent_tracks=pd.Series(dtype=object), child_tracks=pd.Series(dtype=object))
    return {"nodes": nodes, "edges": pd.DataFrame(edges, columns=EDGE_COLUMNS), "events": ev_df}


def run(cfg: dict, workers: int | None = None) -> dict:
    s2 = common.stage_dir(cfg, "S2")
    inputs = [s2 / "labels.zarr", s2 / "detections.parquet"]
    for p in inputs:
        if not p.exists():
            raise FileNotFoundError(f"{p} is missing; run `python scripts/run_poc.py --from S2` first")
    labels = io.open_stack(inputs[0])
    det = pd.read_parquet(inputs[1])
    tcfg = cfg["track"]
    t0 = time.time()
    out = track(lambda t: labels[t], det, labels.shape[0], tcfg)
    secs = time.time() - t0
    nodes, edges, events = out["nodes"], out["edges"], out["events"]

    out_dir = common.stage_dir(cfg, "S3")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {"nodes": out_dir / "nodes.parquet", "edges": out_dir / "edges.parquet", "events": out_dir / "events.parquet"}
    for k, p in paths.items():
        out[k].to_parquet(p, index=False)

    g = nodes.groupby("track_id")
    n_det = g.size()
    span = g["frame"].max() - g["frame"].min() + 1
    et = edges["type"].value_counts().to_dict()
    n_ids = nodes["defect_ids"].map(len)
    changes = nodes.groupby("track_id")["defect_ids"].agg(lambda s: len({tuple(x) for x in s}) > 1)
    acc = events[events["accepted"]] if len(events) else events
    summary = {
        "n_nodes": int(len(nodes)), "n_tracks": int(len(n_det)), "edge_counts": {k: int(et.get(k, 0)) for k in ("link", "gap", "merge", "split")},
        "track_detections": {"median": float(n_det.median()), "p90": float(n_det.quantile(0.9)), "max": int(n_det.max())},
        "track_span_frames": {"median": float(span.median()), "p90": float(span.quantile(0.9)), "max": int(span.max())},
        "tracks_at_least_min_len": int((span >= cfg["features"]["min_len"]).sum()), "min_len": cfg["features"]["min_len"],
        "nodes_in_tracks_at_least_min_len": int(nodes["track_id"].map(span >= cfg["features"]["min_len"]).sum()),
        "link_cost_median": float(edges.loc[edges["type"] == "link", "cost"].median()),
        "links_centroid_only": int((edges.loc[edges["type"] == "link", "iou"].isna() | (edges.loc[edges["type"] == "link", "iou"] < tcfg["iou_min"])).sum()),
        "events_candidates": {k: int((events["type"] == k).sum()) for k in ("merge", "split")} if len(events) else {"merge": 0, "split": 0},
        "events_accepted": {k: int((acc["type"] == k).sum()) for k in ("merge", "split")} if len(acc) else {"merge": 0, "split": 0},
        "defect_ids": {"n_defects": int(nodes["defect_ids"].map(max).max()) if len(nodes) else 0,
                       "nodes_with_several": int((n_ids > 1).sum()), "most_in_a_list": int(n_ids.max()) if len(nodes) else 0,
                       "tracks_with_several": int(nodes.loc[n_ids > 1, "track_id"].nunique()),
                       "tracks_whose_list_changes": int(changes.sum())},
        "frame_offset": cfg["roi"]["t0"], "seconds": secs,
    }
    for p in paths.values():
        io.write_sidecar(p, {"track": tcfg, "features.min_len": cfg["features"]["min_len"]}, inputs, extra={"s3": summary})

    print("\n=== S3 summary ===")
    print(f"{summary['n_nodes']} detections -> {summary['n_tracks']} tracks (chains); edges {summary['edge_counts']}")
    print(f"track length in detections: median {summary['track_detections']['median']:.0f}, p90 {summary['track_detections']['p90']:.0f}, "
          f"max {summary['track_detections']['max']}; span in frames: median {summary['track_span_frames']['median']:.0f}, "
          f"p90 {summary['track_span_frames']['p90']:.0f}, max {summary['track_span_frames']['max']}")
    print(f"tracks spanning >= {summary['min_len']} frames: {summary['tracks_at_least_min_len']} "
          f"({100 * summary['nodes_in_tracks_at_least_min_len'] / summary['n_nodes']:.0f}% of detections)")
    print(f"merge / split candidates {summary['events_candidates']}, accepted {summary['events_accepted']}; "
          f"median link cost {summary['link_cost_median']:.2f}, links on centroid distance only: {summary['links_centroid_only']}")
    d = summary["defect_ids"]
    print(f"defect ids: {d['n_defects']} defects appear; {d['nodes_with_several']} detections ({d['tracks_with_several']} tracks) carry more than "
          f"one id, at most {d['most_in_a_list']} in a list; tracks whose list changes part-way: {d['tracks_whose_list_changes']}")
    return summary
