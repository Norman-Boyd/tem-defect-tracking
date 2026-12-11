"""Run the POC stages in order, as a library call or as `python -m defects.poc.pipeline` (what scripts/run_poc.py and the app call).

    python -m defects.poc.pipeline --config configs/poc.yaml [--from S2] [--to S3] [--workers N]

Stages are separate modules under defects.poc and talk only through files in data/poc/<clip_id>/S<n>_<name>/. A stage that is not
written yet is skipped with a message, so this runs as far as the pipeline currently goes.
"""

from __future__ import annotations

import argparse
import importlib

from . import common

# stage -> module under defects.poc. Add a line when a stage is written.
MODULES = {"S0": "s0_stabilize", "S1": "s1_ignore", "S2": "s2_outlines", "S3": "s3_tracks", "S4": "s4_tracks_table"}
ORDER = ["S0", "S1", "S2", "S3", "S4"]


def run_stages(cfg: dict, start: str = "S0", stop: str = "S4", workers: int | None = None) -> None:
    """Run stages `start` .. `stop` (inclusive) of `cfg`: S0 crop, S1 boundary, S2 outlines, S3 tracks, S4 track table. Each prints its own summary; a marker line `##### Sn #####` precedes each."""
    if ORDER.index(start) > ORDER.index(stop):
        raise ValueError(f"--from {start} is after --to {stop}")
    for stage in ORDER[ORDER.index(start):ORDER.index(stop) + 1]:
        if stage not in MODULES:
            print(f"{stage}: not written yet; stopping here")
            break
        print(f"\n##### {stage} #####", flush=True)
        importlib.import_module(f"defects.poc.{MODULES[stage]}").run(cfg, workers=workers)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/poc.yaml")
    ap.add_argument("--from", dest="start", default="S0", choices=ORDER, help="first stage to run")
    ap.add_argument("--to", dest="stop", default="S4", choices=ORDER, help="last stage to run")
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args(argv)
    run_stages(common.load_config(args.config), args.start, args.stop, args.workers)


if __name__ == "__main__":
    main()
