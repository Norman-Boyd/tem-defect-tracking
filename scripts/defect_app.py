"""Open the defect app: tune every POC parameter with a live preview, draw the grain boundary, run the stages, look at the results.

    python scripts/defect_app.py [--config configs/poc.yaml]
    python scripts/defect_app.py --screenshots DIR      # render every tab to PNGs without a display, then exit

Same as `python -m defects.app`. See src/defects/app/__init__.py for how it relates to the stage scripts.
"""

import sys

from defects.app.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
