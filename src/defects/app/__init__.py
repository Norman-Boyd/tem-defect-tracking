"""Interactive app for the POC pipeline: tune every parameter with a live preview, draw the boundary, run the stages, look at the results.

    python -m defects.app [--config configs/poc.yaml]        (or: python scripts/defect_app.py)

The app does not reimplement anything. The preview calls the same S2 functions the pipeline calls (defects.poc.s2_outlines), the runs
are `python -m defects.poc.pipeline` in a subprocess, and every result shown is read from the stage files. Qt is imported only by the
modules that need it, so `params`, `appcfg`, `status` and `preview` work (and are tested) without a display.
"""
