"""Run the POC pipeline (POC_PLAN.md) from a stage onward.

    python scripts/run_poc.py --config configs/poc.yaml             # S0 to S4
    python scripts/run_poc.py --config configs/poc.yaml --from S3   # rerun from a stage
    python scripts/run_poc.py --config configs/poc.yaml --from S2 --to S3

Stages are separate modules under src/defects/poc/ and talk only through files in
data/poc/<clip_id>/S<n>_<name>/. Stages that are not written yet are skipped with a message, so this runs
as far as the pipeline currently goes (S0 crop, S1 boundary, S2 outlines, S3 tracks, S4 track table). The loop itself lives in defects.poc.pipeline, which the app (scripts/defect_app.py) also runs.
"""

from defects.poc.pipeline import main

if __name__ == "__main__":
    main()
