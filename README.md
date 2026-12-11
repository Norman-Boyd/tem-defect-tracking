# defect-tracking

Research code for tracking defects in in-situ TEM irradiation video: stabilize the video, outline the defects in every frame, link the outlines through time (including merges and splits) and tabulate each track. It is a proof of concept. The detector settings are starting guesses that have not been tuned against ground truth, so treat the outputs as exploratory.

**The data is not included.** The repository holds code, configs and tests only. The video, the stabilized stacks and every stage output are git-ignored, so the pipeline cannot run from a clone alone. The configs refer to a development clip (`movie2_192k_224k`) that is not distributed: point `clip_id`, `paths` and `roi` in a config at your own video. The tests use synthetic data only.

## What is in it

| Part | Where | What it does |
|---|---|---|
| Stage 0, stabilize | `scripts/run_stabilize.py`, `src/defects/stabilize.py` | Sub-pixel cross-correlation registration of the video, with a residual-drift estimate. `stabilization/` is a separate small tool that benchmarks rigid and patch-based correction. |
| M1, preprocess | `scripts/run_preprocess.py` | Flatten the background, invert, and normalize to noise sigmas. |
| M2, detect | `scripts/run_detect.py`, `scripts/detect_control.py` | Blob detection, half-depth masks and filters for extended artifacts. The control runs the same detector on the inverted image to count false alarms. |
| POC pipeline, S0 to S4 | `scripts/run_poc.py --config configs/poc.yaml` | S0 crops a region and measures leftover drift. S1 builds an ignore band and a distance map from a hand-drawn grain boundary. S2 outlines defects. S3 tracks outlines (Hungarian matching on mask overlap, gap closing, merge and split events). S4 writes a per-track table. |
| Stability analysis | `scripts/run_stability.py` | Runs S2 at two detection thresholds, scores how unstable each outline is, and picks a list of outlines for a person to review. |
| Review tools | `scripts/correct.py`, `scripts/build_review_html.py`, `scripts/import_answers.py` | A napari program, and the same tool as one html file for a reviewer without Python, for answering accept, delete, edit, split, add or unsure on each outline. The importer checks a returned results file. |
| App | `scripts/defect_app.py` | One Qt window with every POC parameter, a live detection preview, boundary drawing and the stages as buttons. |

Docstrings and comments refer to stage names (P0, M1, M2, S0 to S4) and to planning documents (`PLAN.md`, `POC_PLAN.md`, `STABILITY_PLAN.md`) that are not part of this repository.

## Setup

```bash
conda env create -f environment.yml     # creates the `defects` env (Python 3.12)
conda activate defects
pip install -e .                        # makes `import defects` work
pytest                                  # synthetic data only, about a minute
```

Developed on WSL2 Ubuntu; the GUI tools use napari and Qt (PyQt6) and run under WSLg. The browser tests in `tests/test_review_html.py` need Playwright browsers (`playwright install chromium firefox`) and are skipped where none can start.

## Usage

Every stage reads the files of the previous stage and writes files for the next, each with a `.json` sidecar that records its parameters, inputs and git commit. Large stacks are never loaded whole: use `defects.io.open_stack` and `iter_frames`.

```bash
python scripts/run_stabilize.py --probe       # file size, header, free memory; reads 5 frames
python scripts/run_stabilize.py               # stage 0
python scripts/run_preprocess.py              # M1
python scripts/run_detect.py                  # M2

python scripts/draw_ignore.py                 # draw the grain boundaries (napari)
python scripts/run_poc.py --config configs/poc.yaml     # S0 to S4
python scripts/make_poc_figures.py            # figures for the stages
python scripts/make_poc_video.py              # tracks as a video

python scripts/run_stability.py               # two-threshold stability analysis
python scripts/correct.py                     # review the list in napari
python scripts/build_review_html.py           # or: one html file for a reviewer
python scripts/import_answers.py results_<name>.zip     # check a returned results file

python scripts/defect_app.py                  # the parameter app
```

Each script's options are described in its module docstring.

## Layout

```
src/defects/        the library (stabilize, preprocess, detect, segment, filters, io, ...)
src/defects/poc/    the POC pipeline, one module per stage, and the stability analysis
src/defects/app/    the Qt parameter app
scripts/            command-line entry points and the review tool
configs/            default.yaml, poc.yaml and the other run configurations
stabilization/      a standalone stabilization benchmark tool
tests/              pytest, synthetic data only
```

No licence has been chosen yet.
