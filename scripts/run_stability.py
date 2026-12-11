"""Run the stability analysis (STABILITY_PLAN.md steps 1-5): the S2 detector at two cutoffs, compare, score, tracks, review list.

    python scripts/run_stability.py [--config configs/poc.yaml] [--frames 8 48] [--out DIR] [--workers N] [--verify-s2 DIR ...]

--frames A B   source frames [A, B) to analyse (default: `stability.frames` in the config; 8 48 is the development range)
--out DIR      output folder (default data/poc/<clip_id>/stability/); nothing in the S2/S3/S4 folders is read for writing or touched
--verify-s2    S2 output folders (each holding labels.zarr) made with one of the two cutoffs; the run's label images are compared with
               theirs frame by frame, and the result is written to <out>/reproduces_s2.json
Writes labels_k<k>.zarr, detections_k<k>.parquet, stability_*.parquet, stability_summary.json and review/review_list.csv; see
defects.poc.stability. Figures: python scripts/make_stability_figures.py.
"""

import argparse
import json
from pathlib import Path

from defects import io
from defects.poc import common, stability


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(io.REPO_ROOT / "configs" / "poc.yaml"))
    ap.add_argument("--frames", nargs=2, type=int, metavar=("A", "B"))
    ap.add_argument("--out")
    ap.add_argument("--workers", type=int)
    ap.add_argument("--verify-s2", nargs="+", metavar="DIR", default=[])
    args = ap.parse_args(argv)

    cfg = common.load_config(args.config)
    out = Path(args.out) if args.out else io.data_dir(cfg, "poc", cfg["clip_id"], "stability")
    summary = stability.run(cfg, frames=args.frames, out_dir=out, workers=args.workers)
    if args.verify_s2:
        f0, f1 = summary["source_frames"]
        res = stability.verify_against_s2(out, args.verify_s2, f0 - cfg["roi"]["t0"], f1 - cfg["roi"]["t0"])
        path = out / "reproduces_s2.json"
        path.write_text(json.dumps(res, indent=2))
        io.write_sidecar(path, {"stability": cfg["stability"]}, [Path(d) / "labels.zarr" for d in args.verify_s2])
        print("\n=== label images against existing S2 outputs ===")
        for r in res:
            print(f"  {r['s2_dir']} (cutoff {r['threshold_snr']}): " + (
                f"{r['identical_frames']} of {r['frames'][1] - r['frames'][0]} frames identical" + (f", differ at {r['differing_frames']}" if r["differing_frames"] else "")
                if r["compared"] else f"not compared ({r['reason']})"))


if __name__ == "__main__":
    main()
